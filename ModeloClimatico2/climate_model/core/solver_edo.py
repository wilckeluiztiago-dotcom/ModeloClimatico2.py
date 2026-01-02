"""
Módulo Solver EDO (Equações Diferenciais Ordinárias)
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Callable, Dict

class IntegradorTemporal:
    def passo(self, estado: Dict[str, np.ndarray], dt: float, func_tendencias: Callable) -> Dict[str, np.ndarray]:
        raise NotImplementedError

class RungeKutta4(IntegradorTemporal):
    """Integrador Runge-Kutta de 4ª ordem (RK4)."""
    
    def passo(self, estado: Dict[str, np.ndarray], dt: float, func_tendencias: Callable) -> Dict[str, np.ndarray]:
        # k1
        k1 = func_tendencias(estado)
        
        # k2
        estado_k2 = {}
        for chave, val in estado.items():
            if chave in k1:
                estado_k2[chave] = val + 0.5 * dt * k1[chave]
            else:
                estado_k2[chave] = val 
                
        k2 = func_tendencias(estado_k2)
        
        # k3
        estado_k3 = {}
        for chave, val in estado.items():
            if chave in k2:
                estado_k3[chave] = val + 0.5 * dt * k2[chave]
            else:
                estado_k3[chave] = val
        
        k3 = func_tendencias(estado_k3)
        
        # k4
        estado_k4 = {}
        for chave, val in estado.items():
            if chave in k3:
                estado_k4[chave] = val + dt * k3[chave]
            else:
                estado_k4[chave] = val
                
        k4 = func_tendencias(estado_k4)
        
        # Combinar
        novo_estado = {}
        for chave, val in estado.items():
            if chave in k1:
                termo = (k1[chave] + 2*k2[chave] + 2*k3[chave] + k4[chave]) / 6.0
                novo_estado[chave] = val + dt * termo
            else:
                novo_estado[chave] = val
                
        return novo_estado
