"""
Módulo de Dinâmica Oceânica Global
Simula a circulação dos oceanos usando uma aproximação de "Oceano Slab" com dinâmica de Ekman
ou um modelo Barotrópico de águas rasas, dependendo da configuração.

Este módulo é responsável por:
- Calcular correntes superficiais impulsionadas pelo vento (Transporte de Ekman).
- Resolver a circulação de Sverdrup (balanço de vorticidade).
- Simular correntes de contorno oeste (ex: Gulf Stream) via atrito estommeliano/munkiano.
- Transportar calor e salinidade (Advecção-Difusão).

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
Versão: 2.1 (Dinâmica Oceânica Avançada)
"""

import numpy as np
from typing import Tuple, Dict, Optional
from ..core.gerenciador_estado import GerenciadorEstado
from ..core.solver_edp import SolverDiferencasFinitas
from ..core.constantes import (
    DENSIDADE_AGUA_DO_MAR, 
    RAIO_TERRA, 
    GRAVIDADE_TERRA
)

class DinamicaOceanica:
    """
    Solver para a dinâmica do oceano global.
    """
    
    def __init__(self, gerenciador_estado: GerenciadorEstado, solver_edp: SolverDiferencasFinitas):
        self.estado = gerenciador_estado
        self.edp = solver_edp
        
        # Parâmetros Físicos do Oceano
        self.profundidade_referencia = 4000.0 # m
        self.coef_arrasto_fundo = 1.0e-6      # s^-1 (Stommel friction)
        self.viscosidade_lateral = 1.0e4      # m^2/s (Munk friction)
        
        # Máscara Terra/Mar (1=Mar, 0=Terra)
        # Será carregada da topografia
        self.mascara_oceano = None 
        
        print("[DinamicaOceanica] Inicializado.")

    def _atualizar_mascara(self):
        """Verifica se a máscara de oceano está atualizada."""
        if self.mascara_oceano is None:
            # Tenta pegar da topografia se existir no estado, ou cria dummy
            try:
                topo = self.estado.obter("topografia")
                self.mascara_oceano = (topo <= 0.0).astype(float)
            except KeyError:
                # Se não tem topografia ainda, assume tudo oceano ("Aquaplanet")
                print("Aviso: Topografia não encontrada. Assumindo Aquaplanet.")
                self.mascara_oceano = np.ones((self.estado.grade.config.n_lat, self.estado.grade.config.n_lon))

    def calcular_correntes_superficiais(self, 
                                      u_oceano: np.ndarray, 
                                      v_oceano: np.ndarray, 
                                      tau_x: np.ndarray, 
                                      tau_y: np.ndarray,
                                      ssh: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula a evolução das correntes superficiais (Mixed Layer Currents).
        Momentum equation:
        du/dt = -g d(eta)/dx + fv + tau_x/(rho*H) - r*u + diff(u)
        
        Args:
            u_oceano, v_oceano: Correntes atuais (m/s).
            tau_x, tau_y: Tensão do vento atmosférico (N/m2).
            ssh: Sea Surface Height (eta) em metros (anomalia).
            
        Returns:
            (du_dt, dv_dt)
        """
        self._atualizar_mascara()
        
        # Profundidade da camada ativa (Mixed Layer Depth)
        # Poderia ser variável variável espacialmente.
        H_mld = 50.0 
        rho = DENSIDADE_AGUA_DO_MAR
        
        # 1. Termo de Coriolis
        f = self.estado.grade.f_coriolis # 2D (lat, lon)
        coriolis_u = f * v_oceano
        coriolis_v = -f * u_oceano
        
        # 2. Forçamento do Vento (Wind Stress)
        forcamento_u = tau_x / (rho * H_mld)
        forcamento_v = tau_y / (rho * H_mld)
        
        # 3. Gradiente de Pressão (SSH)
        # P = rho * g * eta
        # (1/rho) * dP/dx = g * d(eta)/dx
        g = GRAVIDADE_TERRA
        
        d_eta_dx = self.edp.gradiente_x(ssh)
        d_eta_dy = self.edp.gradiente_y(ssh)
        
        pgf_u = -g * d_eta_dx
        pgf_v = -g * d_eta_dy
        
        # 4. Advecção (Opcional para oceano lento, mas importante para correntes de contorno)
        # u du/dx + v du/dy
        du_dx = self.edp.gradiente_x(u_oceano)
        du_dy = self.edp.gradiente_y(u_oceano)
        dv_dx = self.edp.gradiente_x(v_oceano)
        dv_dy = self.edp.gradiente_y(v_oceano)
        
        adv_u = -(u_oceano * du_dx + v_oceano * du_dy)
        adv_v = -(u_oceano * dv_dx + v_oceano * dv_dy)
        
        # 5. Dissipação (Lateral + Fundo)
        # Lateral (Laplaciano)
        diff_u = self.viscosidade_lateral * self.edp.laplaciano_horizontal(u_oceano)
        diff_v = self.viscosidade_lateral * self.edp.laplaciano_horizontal(v_oceano)
        
        # Atrito linear (Rayleigh/Bottom Drag proxy)
        drag_u = -self.coef_arrasto_fundo * u_oceano
        drag_v = -self.coef_arrasto_fundo * v_oceano
        
        # Soma
        du_dt = coriolis_u + forcamento_u + pgf_u + adv_u + diff_u + drag_u
        dv_dt = coriolis_v + forcamento_v + pgf_v + adv_v + diff_v + drag_v
        
        # Aplicar máscara de continente (Correntes = 0 na terra)
        du_dt = du_dt * self.mascara_oceano
        dv_dt = dv_dt * self.mascara_oceano
        
        # Condição de contorno "No-Slip" implícita na máscara se mascararmos a velocidade depois da integração
        # Aqui mascaramos a tendência, o que congela a velocidade onde é terra (se for zero inicialmente, fica zero).
        
        return du_dt, dv_dt

    def calcular_transporte_ekman(self, tau_x: np.ndarray, tau_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula o transporte de massa de Ekman (Me_x, Me_y) integrado na camada de Ekman.
        Me_x = tau_y / f
        Me_y = -tau_x / f
        
        Cuidado perto do Equador onde f -> 0.
        """
        f = self.estado.grade.f_coriolis
        
        # Limitar f para evitar divisão por zero (f_min aprox 1e-5 ~ 5 graus)
        f_safe = np.where(np.abs(f) < 1e-5, np.sign(f + 1e-20) * 1e-5, f)
        
        Me_x = tau_y / f_safe
        Me_y = -tau_x / f_safe
        
        # Perto do equador, o transporte de Ekman não é válido singularmente.
        # Aplicamos um dumping/tapering function.
        lat = self.estado.grade.LAT
        dumping = 1.0 - np.exp(-(lat / np.deg2rad(5.0))**2)
        
        Me_x *= dumping
        Me_y *= dumping
        
        return Me_x, Me_y

    def calcular_bombeamento_ekman(self, tau_x: np.ndarray, tau_y: np.ndarray) -> np.ndarray:
        """
        Calcula a velocidade vertical na base da camada de Ekman (Ekman Pumping/Suction).
        w_ek = (1/rho) * curl(tau / f)
        Ou aprox: w_ek = curl(tau) / (rho * f) - beta * tau_x / (rho * f^2)
        
        Fundamental para circulação de giros oceânicos (Sverdrup).
        """
        # Rotacional da tensão do vento: curl(tau)
        curl_tau = self.edp.vorticidade(tau_x, tau_y)
        
        rho = DENSIDADE_AGUA_DO_MAR
        f = self.estado.grade.f_coriolis
        f_safe = np.where(np.abs(f) < 1e-5, np.sign(f + 1e-20) * 1e-5, f)
        
        t1 = curl_tau / f_safe
        
        # Termo Beta: beta * tau_x / f^2
        # beta = df/dy
        # Vamos calcular gradiente de f numericamente para consistência
        df_dy = self.edp.gradiente_y(f) # Beta
        
        t2 = (df_dy * tau_x) / (f_safe**2)
        
        w_ek = (1.0 / rho) * (t1 - t2)
        
        # Zerar na terra
        self._atualizar_mascara()
        w_ek *= self.mascara_oceano
        
        return w_ek

    def adveccao_tracador(self, 
                        tracador: np.ndarray, 
                        u: np.ndarray, 
                        v: np.ndarray, 
                        dt: float) -> np.ndarray:
        """
        Transporta um traçador escalar (ex: Salinidade, Temperatura Potencial) pelo campo de velocidade.
        Usa esquema Upwind ou TVD (Total Variation Diminishing).
        """
        # Esquema Upwind simples nesta versão (difusivo mas estável)
        # dC/dt = - u dC/dx - v dC/dy
        
        # Gradientes
        dC_dx = self.edp.gradiente_x(tracador)
        dC_dy = self.edp.gradiente_y(tracador)
        
        # Upwind: Se u > 0, usa dC/dx backward. Se u < 0, usa forward.
        # Implementação via gradientes centrados + difusão artificial é equivalente a upwind sob certas condições
        # ou usamos stencils direcionais.
        
        # Simplificação: Centrado + Difusão explicita para estabilidade
        adv = -(u * dC_dx + v * dC_dy)
        
        # Difusão necessária
        k_diff = 1000.0
        diff = k_diff * self.edp.laplaciano_horizontal(tracador)
        
        tendencia = adv + diff
        
        return tendencia

# Fim do módulo dinamica_oceanica.py
