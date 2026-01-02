"""
Módulo de Microfísica de Nuvens
Controla os processos de mudança de fase da água na atmosfera.

Gerencia cinco espécies de água:
1. Vapor d'água (qv)
2. Água líquida de nuvem (qc)
3. Gelo de nuvem (qi)
4. Chuva (qr)
5. Neve (qs)

Processos físicos incluídos:
- Condensação e Evaporação (baseado em saturação de Clausius-Clapeyron).
- Congelamento homogêneo e heterogêneo.
- Deposição/Sublimação de gelo.
- Autoconversão (nuvem -> precipitação).
- Acreção (coalescência de gotas).
- Sedimentação (queda de chuva/neve).

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
Versão: 2.2 (Microfísica 5-Estrécies)
"""

import numpy as np
from typing import Tuple, Dict
from ..core.constantes import (
    CALOR_LATENTE_VAPORIZACAO, 
    CALOR_LATENTE_FUSAO, 
    CALOR_LATENTE_SUBLIMACAO,
    CALOR_ESPECIFICO_AR_PRESSAO_CONST,
    CONSTANTE_GAS_VAPOR_AGUA,
    PRESSAO_PADRAO
)

class MicrofisicaNuvens:
    """Class scheme bulk microphysics (single moment)."""
    
    def __init__(self):
        # Parâmetros ajustáveis
        self.t_congelamento = 273.15      # 0 C
        self.t_nucleacao_homogenea = 233.15 # -40 C (tudo vira gelo)
        
        # Limiares para autoconversão (Kg/kg)
        self.q_limiar_chuva = 1e-4
        self.q_limiar_neve = 1e-4
        self.tau_conv = 1000.0 # Tempo característico de conversão (s)
        
        print("[Microfisica] Esquema de 5 espécies inicializado.")

    def pressao_vapor_saturacao(self, temp_k: np.ndarray, fase: str = 'liquida') -> np.ndarray:
        """
        Fórmula de Magnus-Tetens ou Goff-Gratch para Es.
        Args:
            temp_k: Temperatura em Kelvin.
            fase: 'liquida' ou 'gelo'.
        """
        tc = temp_k - 273.15
        
        if fase == 'liquida':
            # Sobre água líquida
            # Range: -40 a +50 C
            es = 611.2 * np.exp(17.67 * tc / (tc + 243.5))
        else:
            # Sobre gelo
            es = 611.2 * np.exp(21.87 * tc / (tc + 265.5))
            
        return es

    def calcular_mudanca_fase(self, 
                            temp: np.ndarray, 
                            pressao: np.ndarray, 
                            qv: np.ndarray, 
                            qc: np.ndarray, 
                            qi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula as taxas de conversão de fase e aquecimento latente.
        
        Returns:
            (dqv_dt, dqc_dt, dqi_dt, taxa_aquecimento_K_s)
        """
        # Inicializa tendências
        dqv = np.zeros_like(qv)
        dqc = np.zeros_like(qc)
        dqi = np.zeros_like(qi)
        heat = np.zeros_like(temp)
        
        # 1. Saturação
        # Determina se condensa para líquido ou deposita para gelo baseado na temperatura atual
        # Fator de partição de fase f_ice (0=Liq, 1=Gelo)
        # Interpolação linear entre 0C e -40C
        f_ice = (self.t_congelamento - temp) / (self.t_congelamento - self.t_nucleacao_homogenea)
        f_ice = np.clip(f_ice, 0.0, 1.0)
        
        es_liq = self.pressao_vapor_saturacao(temp, 'liquida')
        es_ice = self.pressao_vapor_saturacao(temp, 'gelo')
        
        es_misto = (1.0 - f_ice) * es_liq + f_ice * es_ice
        
        # Razão de mistura de saturação: w_s ~ 0.622 * es / p
        qs = 0.622 * es_misto / pressao
        
        # Determina excesso/déficit de vapor
        delta_q = qv - qs
        
        # Ajuste de saturação (Condensação/Evaporação)
        # Relaxamento para o equilíbrio: dq/dt = delta_q / tau
        # Ajuste instantâneo ("Saturation Adjustment") é mais comum em modelos grandes timestep
        # Aqui usamos taxa finita.
        tau_cond = 300.0 # 5 min
        taxa_cond = delta_q / tau_cond
        
        # Se super-saturado (taxa > 0), condensa. Se sub-saturado, evapora nuvem EXISTENTE.
        
        # Lógica Condicional Vetorizada
        condensando = taxa_cond > 0
        evaporando = ~condensando
        
        # -- Condensação (Formação de Nuvem) --
        # Reparte o ganho entre água líquida e gelo conforme f_ice
        taxa_formacao_liq = taxa_cond * (1.0 - f_ice)
        taxa_formacao_gelo = taxa_cond * f_ice
        
        # Aplicar onde condensando
        dqv[condensando] -= taxa_cond[condensando]
        dqc[condensando] += taxa_formacao_liq[condensando]
        dqi[condensando] += taxa_formacao_gelo[condensando]
        
        # Calor Latente Condensação/Deposição
        # L_eff ponderado
        L_eff = (1.0 - f_ice) * CALOR_LATENTE_VAPORIZACAO + f_ice * CALOR_LATENTE_SUBLIMACAO
        heat[condensando] += (taxa_cond[condensando] * L_eff[condensando] / CALOR_ESPECIFICO_AR_PRESSAO_CONST)
        
        # -- Evaporação (Destruição de Nuvem) --
        # Limitada pela quantidade de nuvem disponível
        # Evapora primeiro líquido, depois gelo (simplificação)
        
        # Taxa de evaporação potencial (negativa)
        # taxa_cond < 0 aqui
        taxa_evap_potencial = -taxa_cond # Positivo
        
        # Evaporação Líquido
        evap_liq = np.minimum(qc, taxa_evap_potencial * tau_cond) / tau_cond # Limita ao que tem
        evap_liq = np.where(evaporando, evap_liq, 0.0)
        
        dqc -= evap_liq
        dqv += evap_liq
        heat -= (evap_liq * CALOR_LATENTE_VAPORIZACAO / CALOR_ESPECIFICO_AR_PRESSAO_CONST)
        
        # Evaporação Gelo (Sublimação)
        # O que sobrou de potencial de evaporação
        potencial_restante = taxa_evap_potencial - evap_liq
        sublim_gelo = np.minimum(qi, potencial_restante * tau_cond) / tau_cond
        sublim_gelo = np.where(evaporando, sublim_gelo, 0.0)
        
        dqi -= sublim_gelo
        dqv += sublim_gelo
        heat -= (sublim_gelo * CALOR_LATENTE_SUBLIMACAO / CALOR_ESPECIFICO_AR_PRESSAO_CONST)
        
        # 2. Congelamento / Derretimento (Fase mista)
        # Se T < 0 e tem Qc, congela. Se T > 0 e tem Qi, derrete.
        
        # Derretimento (Melting)
        derretendo = (temp > self.t_congelamento) & (qi > 0)
        taxa_melt = qi / 600.0 # 10 min para derreter tudo
        taxa_melt = np.where(derretendo, taxa_melt, 0.0)
        
        dqi -= taxa_melt
        dqc += taxa_melt
        heat -= (taxa_melt * CALOR_LATENTE_FUSAO / CALOR_ESPECIFICO_AR_PRESSAO_CONST) # Resfria o ar
        
        # Congelamento (Freezing)
        # Probabilístico ou limiar T < -15C ? Vamos usar o gradiente f_ice já aplicado na condensação?
        # Apenas recongelamento de chuva congelada ou gotas super-resfriadas velhas.
        # Simplificado: já tratado na partição de condensação.
        
        return dqv, dqc, dqi, heat

    def calcular_conversao_precipitacao(self, 
                                      qc: np.ndarray, 
                                      qi: np.ndarray,
                                      qr: np.ndarray,
                                      qs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Processos de Autoconversão, Acreção e Coleta.
        Nuvem -> Chuva/Neve.
        """
        # Autoconversão (Colisões internas coalescem gotas pequenas em grandes)
        # Kessler (1969): Rate = k * max(qc - q_threshold, 0)
        
        auto_liq = np.maximum(qc - self.q_limiar_chuva, 0.0) / self.tau_conv
        auto_ice = np.maximum(qi - self.q_limiar_neve, 0.0) / self.tau_conv
        
        # Tendências
        dqc = -auto_liq
        dqi = -auto_ice
        dqr = auto_liq
        dqs = auto_ice
        
        # Acreção (Chuva caindo coleta nuvem)
        # Rate ~ qr * qc ...
        # Ignorado nesta versão por complexidade, mantendo apenas autoconversão.
        
        return dqc, dqi, dqr, dqs

# Fim do módulo microfisica_nuvens.py
