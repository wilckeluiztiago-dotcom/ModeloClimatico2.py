"""
Módulo de Formação de Gelo Marinho
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from ..core.constantes import CALOR_LATENTE_FUSAO, DENSIDADE_AGUA_DO_MAR

class FormacaoGeloMarinho:
    def calcular_formacao(self, temp_oceano: np.ndarray, ponto_congelamento: float = -1.8) -> tuple:
        diferenca_temp = np.minimum(temp_oceano - ponto_congelamento, 0.0)
        
        profundidade = 50.0
        cp = 3993.0
        
        deficit_energia = DENSIDADE_AGUA_DO_MAR * cp * profundidade * diferenca_temp
        
        nova_massa_gelo = -deficit_energia / CALOR_LATENTE_FUSAO
        nova_massa_gelo = np.maximum(nova_massa_gelo, 0.0)
        
        temp_corrigida = np.where(temp_oceano < ponto_congelamento, ponto_congelamento, temp_oceano)
        
        return nova_massa_gelo, temp_corrigida
