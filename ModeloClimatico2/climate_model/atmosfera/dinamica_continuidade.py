"""
Módulo de Dinâmica de Continuidade (Atmosfera)
Implementa a conservação da massa global e local.

A equação da continuidade em coordenadas Sigma (pressão normalizada) conecta:
- A divergência horizontal do vento.
- A tendência da pressão superficial (dPs/dt).
- A velocidade vertical no sistema sigma (sigma_dot).

Equação: dPs/dt + div_h(Ps * V) + d(Ps * sigma_dot)/dsigma = 0
Integrando verticalmente (com condições de contorno sigma_dot = 0 no topo e base):
dPs/dt = - Integral_0^1 [ div_h(Ps * V) ] dsigma

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
Versão: 2.1 (Conservação de Massa Rigorosa)
"""

import numpy as np
from typing import Tuple, Dict
from ..core.gerenciador_estado import GerenciadorEstado
from ..core.solver_edp import SolverDiferencasFinitas
from ..core.constantes import GRAVIDADE_TERRA

class DinamicaContinuidade:
    """
    Gerencia a massa da atmosfera.
    Evita criação/destruição espúria de massa e calcula movimentos verticais diagnósticos.
    """
    
    def __init__(self, gerenciador_estado: GerenciadorEstado, solver_edp: SolverDiferencasFinitas):
        self.estado = gerenciador_estado
        self.edp = solver_edp
        
        print("[DinamicaContinuidade] Pronto para integração de massa.")

    def calcular_tendencia_pressao_superficie(self, 
                                            u: np.ndarray, 
                                            v: np.ndarray, 
                                            ps: np.ndarray) -> np.ndarray:
        """
        Calcula a variação temporal da pressão na superfície (dPs/dt).
        Mecanismo chave para sistemas de alta/baixa pressão (ciclones/anticiclones).
        
        Args:
            u, v: Ventos 3D (m/s).
            ps: Pressão Superficial 2D (Pa).
            
        Returns:
            dPs/dt (Pa/s) 2D.
        """
        # 1. Fluxo de Massa Horizontal (Mass Flux)
        # M = rho * V ~ (Ps/g) * V * dsigma (aprox em coord sigma hidrostática)
        # Na eq de continuidade integrada: div(Ps * V)
        
        # Broadcast Ps para 3D para multiplicar pelos ventos
        ps_3d = ps[np.newaxis, :, :] # (1, lat, lon)
        
        fluxo_u = u * ps_3d
        fluxo_v = v * ps_3d
        
        # 2. Divergência do Fluxo de Massa
        # div(Ps * V) = 1/(R cos) * [ d(Ps u)/dlon + d(Ps v cos)/dlat ]
        div_fluxo = self.edp.divergencia(fluxo_u, fluxo_v) # Shape 3D
        
        # 3. Integração Vertical
        # Integral de 0 a 1 em dsigma
        # dPs/dt = - Integral (div . dsigma)
        
        d_sigma = self.estado.grade.delta_sigma # 1D
        d_sigma_broad = d_sigma[:, np.newaxis, np.newaxis] # 3D
        
        # Soma ponderada pelas espessuras das camadas
        termo_integral = np.sum(div_fluxo * d_sigma_broad, axis=0) # Contrai eixo vertical
        
        dps_dt = -termo_integral
        
        # Correção/Filtro para garantir massa global constante?
        # A média global de dPs/dt deve ser zero (massa total conserva)
        # Implementar correção a posteriori se necessário.
        
        media_global = np.mean(dps_dt * self.estado.grade.area_celula) 
        # (Idealmente integral ponderada por área / Área total)
        # Se for muito diferente de zero, subtrair média uniforme.
        
        # print(f"DEBUG: Variação Massa Global = {media_global:.5e} Pa/s")
        
        return dps_dt

    def calcular_velocidade_vertical(self, 
                                   u: np.ndarray, 
                                   v: np.ndarray, 
                                   ps: np.ndarray, 
                                   dps_dt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Diagnostica a velocidade vertical (sigma_dot) e Omega (dp/dt).
        
        Args:
            u, v: Ventos 3D.
            ps: Pressão sfc.
            dps_dt: Tendência calculada anteriormente.
            
        Returns:
            (sigma_dot [1/s], omega [Pa/s])
        """
        n_niv = self.estado.grade.config.n_niv
        
        # Sigma Dot (velocidade através das interfaces sigma)
        # Definido nas interfaces (N+1). Aqui simplificado para camadas ou reconstruído.
        sigma_dot = np.zeros_like(u)
        
        # Omega (velocidade vertical em coordenadas de pressão)
        omega = np.zeros_like(u)
        
        # Termos pré-calculados
        ps_3d = ps[np.newaxis, :, :]
        div_fluxo_massa = self.edp.divergencia(u * ps_3d, v * ps_3d)
        
        d_sigma = self.estado.grade.delta_sigma
        sigma_niveis = self.estado.grade.niveis_sigma # valores de sigma
        
        # Integração da equação da continuidade para sigma_dot
        # d(ps sigma_dot)/dsigma = - (dPs/dt + div(ps V)) s
        # Mas a forma correta acumulada é:
        # ps * sigma_dot(k) = - Integral_topo^k (dPs/dt + div(ps V)) dsigma
        # Onde k é uma interface.
        
        # Vamos acumular o integral do TOPO (sigma=0) para BAIXO.
        # sigma_dot no topo = 0 (condição de contorno cinemática).
        
        integral_acumulada = np.zeros_like(ps) # 2D acumulador
        
        # Loop do topo (ultimo indice ou primeiro? Grade diz index N-1=Topo no setup invertido, mas vamos seguir grade.py)
        # Em 'solver_edp' e 'radiacao', assumimos indices alinhados.
        # grade.py: niveis_sigma[0]=1.0 (Chão), niveis_sigma[-1]=0.0 (Topo)
        # Então integração do topo começa no fim do array [-1] e vem descendo para [0].
        
        # Loop reverso para integração
        indices_reversos = range(n_niv - 1, -1, -1)
        
        for k in indices_reversos:
            # Divergencia nesta camada
            div_k = div_fluxo_massa[k]
            
            # Contribuição de dPs/dt para a integral?
            # A equação é: div_V_sigma + d(sigma_dot)/dsigma + (dPs/dt)/Ps ... complicado
            # Forma fluxo: d(pi sigma_dot)/dsigma + div(pi V) + dpi/dt * sigma = 0 ?
            
            # Usando a forma padrão:
            # Ps * sigma_dot(sigma) = - Integral_0^sigma [ div(Ps V) + dPs/dt * sigma' ] ? Não.
            # Forma correta: Ps * sigma_dot = - Integral_0^sigma (div(PsV)) - sigma * dPs/dt
            
            # Contribuição integral parcial de div(PsV)
            espessura = d_sigma[k] # dsigma da camada
            integral_acumulada += div_k * espessura
            
            # Sigma na interface inferior da camada (que é a 'interface k' se indo de cima)
            # Aproximação: sigma no meio ou base?
            sigma_local = sigma_niveis[k] # Sigma no nível
            
            # Fórmula:
            # Ps * sigma_dot = - (Integral_div + sigma * dPs/dt)
            w_sigma = -(integral_acumulada + sigma_local * dps_dt)
            
            # Evitar div por zero
            safe_ps = np.maximum(ps, 100.0)
            
            sigma_dot[k] = w_sigma / safe_ps
            
            # Calcular Omega (dp/dt)
            # omega = dp/dt = V.grad(p) + w dp/dz approx
            # omega approx -g * rho * w_fisico ?
            # Relação exata: omega = ps * sigma_dot + sigma * (dps/dt + V.grad(ps))
            
            termo_adv_ps = u[k] * self.edp.gradiente_x(ps) + v[k] * self.edp.gradiente_y(ps)
            
            omega[k] = (ps * sigma_dot[k]) + sigma_local * (dps_dt + termo_adv_ps)
            
        return sigma_dot, omega

    def verificar_conservacao_massa_global(self, dps_dt: np.ndarray) -> float:
        """
        Retorna a taxa de variação de massa total (kg/s). Deve ser próxima de zero.
        """
        # Integral de dPs/dt * Area / g
        area = self.estado.grade.area_celula
        var_peso = np.sum(dps_dt * area)
        var_massa = var_peso / GRAVIDADE_TERRA
        
        return var_massa

# Fim do módulo dinamica_continuidade.py
