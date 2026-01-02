"""
Módulo de Cobertura de Neve (Criosfera Terrestre)
Gerencia a acumulação, metamorfismo e derretimento do manto de neve.

Processos:
- Balanço de massa e energia da neve.
- Variação do albedo da neve com envelhecimento (Snow aging).
- Isolamento térmico do solo pela neve.
- Compactação e mudança de densidade.

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
Versão: 2.1 (Neve Avançada)
"""

import numpy as np
from typing import Tuple
from ..core.constantes import CALOR_LATENTE_FUSAO, CALOR_ESPECIFICO_AGUA_MAR

class CoberturaNeve:
    """Modelo de neve 'Single-layer' com propriedades variáveis."""
    
    def __init__(self):
        # Parâmetros
        self.albedo_neve_fresca = 0.85
        self.albedo_neve_velha = 0.50
        self.taxa_envelhecimento = 1.0e-6 # s^-1
        
        print("[CoberturaNeve] Inicializado.")

    def atualizar_neve(self, 
                     massa_neve: np.ndarray, 
                     albedo_atual: np.ndarray,
                     taxa_nevada: np.ndarray, 
                     fluxo_calor_liquido: np.ndarray,
                     temp_ar: np.ndarray,
                     dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula a evolução da neve.
        
        Args:
            massa_neve: SWE (Snow Water Equivalent) kg/m2.
            albedo_atual: Albedo atual da neve.
            taxa_nevada: kg/m2/s.
            fluxo_calor_liquido: W/m2 (positivo aquece a neve).
            temp_ar: K.
            dt: passo de tempo.
        
        Returns:
            (dMassa/dt, Escoamento, Novo_Albedo)
        """
        # 1. Acumulação
        # Nevada reseta o albedo para fresco se for significativa (> 1mm)
        limiar_refresh = 1.0 # kg/m2
        nevada_total = taxa_nevada * dt
        
        novo_albedo = albedo_atual.copy()
        refresh_mask = nevada_total > limiar_refresh
        novo_albedo[refresh_mask] = self.albedo_neve_fresca
        
        # Envelhecimento (Decaimento exponencial do albedo)
        # Se T > 0, decai mais rápido
        fator_temp = np.where(temp_ar > 273.15, 5.0, 1.0)
        decaimento = self.taxa_envelhecimento * fator_temp * dt
        novo_albedo = np.maximum(novo_albedo - decaimento, self.albedo_neve_velha)
        
        # 2. Derretimento (Melt)
        # Energia disponível para fusão: Q_net > 0 e T_neve = 0C.
        # Assumindo que neve está em 0C se Q_net > 0 (balanço energia simplificado)
        
        energia_fusao = np.maximum(fluxo_calor_liquido, 0.0)
        taxa_derretimento = energia_fusao / CALOR_LATENTE_FUSAO
        
        # Não pode derreter mais do que existe
        neve_disp = massa_neve / dt # Taxa máxima
        fusao_real = np.minimum(taxa_derretimento, neve_disp)
        
        # Se T_ar << 0, fluxo pode ser positivo mas neve fria precisa aquecer antes de derreter
        # Capacidade térmica da neve (Cold Content) ignorada aqui. 
        # Modelo simples: Só derrete se T_ar > -2C (proxy)
        frio_extremo = temp_ar < 271.15
        fusao_real[frio_extremo] = 0.0
        
        # 3. Balanço de Massa
        dmassa_dt = taxa_nevada - fusao_real
        
        # Escoamento (Meltwater runoff)
        escoamento = fusao_real
        
        return dmassa_dt, escoamento, novo_albedo

    def obter_profundidade(self, massa_neve: np.ndarray) -> np.ndarray:
        """Estimativa de profundidade baseada em densidade variável."""
        # Densidade aumenta com a massa (compactação)
        # Rho = 100 (fresca) a 400 (velha/compacta)
        
        # Modelo simples: Rho = 100 + 0.5 * Massa
        densidade = 100.0 + 0.5 * massa_neve
        densidade = np.minimum(densidade, 500.0)
        
        profundidade = massa_neve / densidade
        return profundidade

# Fim do módulo cobertura_neve.py
