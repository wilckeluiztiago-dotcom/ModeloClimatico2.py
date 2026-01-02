"""
Módulo de Precipitação
Autor: Luiz Tiago Wilcke
"""

import numpy as np

class Precipitacao:
    def calcular_chuva(self, q_nuvem: np.ndarray, temp: np.ndarray) -> tuple:
        limiar_q = 1e-4
        k_conv = 1.0e-3
        
        producao_chuva = k_conv * np.maximum(q_nuvem - limiar_q, 0.0)
        
        dqc_dt = -producao_chuva
        
        rho_ar = 1.2
        dz = 8000.0 / 10.0
        
        taxa_chuva_sup = np.sum(producao_chuva * rho_ar * dz, axis=0)
        
        e_neve = (temp[-1, :, :] < 273.15)
        
        taxa_neve = np.where(e_neve, taxa_chuva_sup, 0.0)
        taxa_chuva = np.where(~e_neve, taxa_chuva_sup, 0.0)
        
        return dqc_dt, taxa_chuva, taxa_neve
