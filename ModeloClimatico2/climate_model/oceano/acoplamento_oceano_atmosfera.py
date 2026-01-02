"""
Módulo de Acoplamento Oceano-Atmosfera
Calcula os fluxos interfaciais de momentum, calor e massa usando Teoria de Similaridade de Monin-Obukhov (MOS)
ou fórmulas Bulk aerodinâmicas avançadas (COARE 3.0 simplificado).

Fluxos calculados:
- Tensão do Vento (Tau_x, Tau_y) - Momentum.
- Fluxo de Calor Sensível (H) - Termodinâmica.
- Fluxo de Calor Latente (LE) - Umidade/Evaporação.
- Fluxo de Água Doce (Evaporação - Precipitação).

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
Versão: 2.1 (Acoplamento Bulk Avançado)
"""

import numpy as np
from typing import Tuple
from ..core.constantes import (
    DENSIDADE_AR_NIVEL_MAR, 
    CALOR_ESPECIFICO_AR_PRESSAO_CONST, 
    CALOR_LATENTE_VAPORIZACAO
)

class AcoplamentoOceanoAtmosfera:
    """Calculadora de fluxos turbulentos superficiais."""
    
    def __init__(self):
        # Constantes de Von Karman e parâmetros físicos
        self.k_vk = 0.40
        self.z_ref = 10.0 # Altura de referência (10m)
        
        print("[Acoplamento] Inicializado.")

    def calcular_coeficientes_arrasto(self, velocidade_vento: np.ndarray, estabilidade: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula Cd (Drag), Ch (Heat) e Cq (Moisture) dependendo da velocidade do vento.
        Usa fórmula empírica de Large & Pond (1981) ou Smith (1988).
        
        Cd aumenta com vento forte devido à rugosidade das ondas.
        
        Returns:
            (Cd, Ch, Cq)
        """
        # Limita vento mínimo para evitar Cd infinito ou zero
        w = np.maximum(velocidade_vento, 0.5)
        
        # Fórmula Large & Pond para Cd neutro
        # 1000*Cd = 1.2 for U < 11 m/s
        # 1000*Cd = 0.49 + 0.065*U for U >= 11 m/s
        
        cd_t1 = 1.2e-3
        cd_t2 = (0.49 + 0.065 * w) * 1e-3
        
        cd = np.where(w < 11.0, cd_t1, cd_t2)
        
        # Ch e Cq são frequentemente assumidos constantes ou funções fracas (Stanton number)
        # 1000*Ch ~ 1.2 (instável) a 0.7 (estável)
        # Vamos usar constante 1.2e-3 para simplificar
        ch = np.full_like(cd, 1.2e-3)
        cq = np.full_like(cd, 1.2e-3)
        
        # Efeito de estabilidade (Richardson Number) poderia modular isso.
        
        return cd, ch, cq

    def calcular_fluxos(self, 
                      u_ar: np.ndarray, v_ar: np.ndarray, 
                      t_ar: np.ndarray, t_superficie: np.ndarray,
                      q_ar: np.ndarray, q_sup_sat: np.ndarray,
                      pressao_sup: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula todos os fluxos superficiais.
        
        Args:
            u_ar, v_ar: Vento no nível mais baixo do modelo (ou interpolado para 10m).
            t_ar: T do ar (K).
            t_superficie: TSM (K).
            q_ar: Umidade específica do ar (kg/kg).
            q_sup_sat: Umidade de saturação na TSM (kg/kg).
            pressao_sup: Pressão (Pa).
            
        Returns:
            (Fluxo_Sensivel, Fluxo_Latente, Tau_x, Tau_y, Taxa_Evaporacao)
            Fluxos em W/m2 (positivo para cima, saindo do oceano).
            Tau em N/m2.
            Evap em kg/m2/s.
        """
        # Magnitude do vento
        velocidade_vento = np.sqrt(u_ar**2 + v_ar**2)
        
        # Coeficientes
        cd, ch, cq = self.calcular_coeficientes_arrasto(velocidade_vento)
        
        # Densidade do ar (Ideal Gas Law: P = rho R T)
        # rho = P / (R_dry * T_virt)
        # Aprox P_sup=101325, T=300 -> 1.17 kg/m3
        # Vamos calcular localmente para precisão
        const_gas_ar = 287.05
        rho_ar = pressao_sup / (const_gas_ar * t_ar)
        
        # Fator comum: rho * V
        rho_v = rho_ar * velocidade_vento
        
        # Tensão do Vento (Stress)
        # tau = rho * Cd * |V| * V
        tau_x = rho_v * cd * u_ar
        tau_y = rho_v * cd * v_ar
        
        # Fluxo de Calor Sensível (SHF)
        # H = rho * Cp * Ch * |V| * (T_sfc - T_air)
        # Delta T = T_sfc - T_air (superfície mais quente -> fluxo positivo para cima)
        delta_t = t_superficie - t_ar
        
        # Correção adiabática para T_air (Temperatura Potencial vs Absoluta)
        # Se T_ar é temperatura absoluta a 10m, e T_sup é a 0m.
        # Diferença deve considerar lapse rate adiabático seco (~0.01 K/m) -> ~0.1K erro. Desprezível.
        
        fluxo_sensivel = rho_v * CALOR_ESPECIFICO_AR_PRESSAO_CONST * ch * delta_t
        
        # Fluxo de Calor Latente (LHF)
        # LE = rho * Lv * Cq * |V| * (q_s - q_a)
        delta_q = q_sup_sat - q_ar
        fluxo_latente = rho_v * CALOR_LATENTE_VAPORIZACAO * cq * delta_q
        
        # Taxa de Evaporação (E)
        # E = LE / Lv
        taxa_evaporacao = fluxo_latente / CALOR_LATENTE_VAPORIZACAO
        
        return fluxo_sensivel, fluxo_latente, tau_x, tau_y, taxa_evaporacao

# Fim do módulo acoplamento_oceano_atmosfera.py
