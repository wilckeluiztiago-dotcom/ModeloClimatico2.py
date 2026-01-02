"""
Módulo de Camada Mista Oceânica (Thermodynamics & Mixed Layer)
Gerencia a evolução térmica da camada superficial do oceano.

Processos:
- Absorção de radiação solar (penetração exponencial).
- Trocas turbulenta de calor com a atmosfera (Sensível + Latente).
- Resfriamento por onda longa.
- Dinâmica de Entrainment (aprofundamento da camada mista por turbulência).
- Convecção oceânica (instabilidade estática se resfriar o topo).

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
Versão: 2.1 (Termodinâmica Oceânica)
"""

import numpy as np
from typing import Tuple
from ..core.constantes import (
    DENSIDADE_AGUA_DO_MAR, 
    CALOR_ESPECIFICO_AGUA_MAR,
    CALOR_LATENTE_FUSAO
)

class CamadaMista:
    """Modelo de Camada Mista tipo Bulk (Kraus-Turner simplificado)."""
    
    def __init__(self):
        # Parâmetros
        self.profundidade_minima = 10.0 # m
        self.absorcao_solar_tipo = 'jerlov_1' # Tipo de água ótica
        
        print("[CamadaMista] Inicializado.")

    def calcular_tendencia_temperatura(self, 
                                     tsm: np.ndarray, 
                                     fluxo_liquido_superficie: np.ndarray, 
                                     fluxo_ondas_curtas: np.ndarray,
                                     profundidade: float = 50.0) -> np.ndarray:
        """
        Calcula d(TSM)/dt.
        
        Args:
            tsm: Temperatura da Superfície do Mar (C ou K).
            fluxo_liquido_superficie: Soma de todos fluxos (Solar + LW + SH + LH) em W/m2. Positivo = Aquecendo oceano.
            fluxo_ondas_curtas: Apenas a parte solar (para cálculo de penetração).
            profundidade: Espessura da camada mista (H).
        
        Returns:
            dTSM/dt (K/s).
        """
        # 1. Penetração da Radiação Solar
        # Nem toda luz solar fica na camada mista. Parte penetra abaixo de H.
        # I(z) = I0 * (R * exp(-z/zeta1) + (1-R) * exp(-z/zeta2))
        # Simplificado: Fração absorvida na camada H
        # f_abs = 1 - exp(-H / k_ext)
        k_extincao = 0.1 # m^-1 (Água clara)
        fracao_absorvida = 1.0 - np.exp(-profundidade * k_extincao)
        
        # Ajuste o fluxo solar efetivo que aquece a camada
        # Q_solar_eff = Q_solar_in * fracao_absorvida
        # Os outros fluxos (Latente, Sensivel, LW) atuam na "pele" (superficie), então absorvidos 100% na camada mista
        
        fluxo_nao_solar = fluxo_liquido_superficie - fluxo_ondas_curtas
        fluxo_solar_absorvido = fluxo_ondas_curtas * fracao_absorvida
        
        fluxo_total_camada = fluxo_nao_solar + fluxo_solar_absorvido
        
        # 2. Capacidade Térmica
        # Inércia = rho * Cp * H
        inercia_termica = DENSIDADE_AGUA_DO_MAR * CALOR_ESPECIFICO_AGUA_MAR * profundidade
        
        dtsm_dt = fluxo_total_camada / inercia_termica
        
        return dtsm_dt

    def ajustar_conveccao(self, tsm: np.ndarray, temp_profunda: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simula convecção oceânica profunda.
        Se TSM < T_profunda (instabilidade estática na coluna d'água, considerando salinidade constante),
        mistura as águas.
        
        Args:
            tsm: Temperatura sup.
            temp_profunda: Temperatura da camada abissal (ex: fixo 4C ou variável).
            
        Returns:
            (tsm_ajustada, temp_profunda_ajustada)
        """
        # Densidade depende de T (e S). Simplificação: rho diminui com T.
        # Se TSM < T_prof, água superficial é mais densa -> afunda.
        
        instavel = tsm < temp_profunda
        
        # Mistura (Assumindo volumes iguais ou infinitos da camada profunda)
        # Se camada profunda for muito maior, TSM tende a T_prof.
        # Vamos assumir mistura completa conservativa com uma camada profunda de espessura H_prof = 10 * H_sup
        ratio_vol = 10.0
        
        t_mistura = (tsm + ratio_vol * temp_profunda) / (1.0 + ratio_vol)
        
        tsm_nova = np.where(instavel, t_mistura, tsm)
        t_prof_nova = np.where(instavel, t_mistura, temp_profunda)
        
        return tsm_nova, t_prof_nova

    def calcular_profundidade_diagnostica(self, wind_speed: np.ndarray, latitude: np.ndarray) -> np.ndarray:
        """
        Estima a profundidade Climatológica da Camada Mista (MLD).
        Aprofunda com vento forte e resfriamento. Raso no verão/equador.
        Formula empírica simples.
        """
        # Base: 30m
        # Efeito vento: + 2 * V_vento
        # Efeito latitude: + abs(lat/90) * 50
        
        mld = 30.0 + 3.0 * wind_speed + 50.0 * np.abs(np.deg2rad(latitude)) / (np.pi/2)
        
        # Limites
        mld = np.clip(mld, 10.0, 500.0) # Máximo 500m em conveccao de inverno
        
        return mld

# Fim do módulo camada_mista.py
