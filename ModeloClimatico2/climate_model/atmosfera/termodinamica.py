"""
Módulo de Termodinâmica Atmosférica
Implementa a conservação de energia e a evolução da temperatura na atmosfera.
Resolve a equação para a temperatura potencial (Theta) ou temperatura absoluta (T).

A termodinâmica é central para o modelo climático, governando:
- Estabilidade vertical (convecção).
- Formação de nuvens (saturação).
- Gradientes de pressão (via equação hipsométrica).
- Ventos térmicos.

Equação da Energia Termodinâmica:
d(Theta)/dt = - V . grad(Theta) - w . d(Theta)/dp + Q_diabatico
onde Q_diabatico inclui radiação, calor latente e difusão.

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
Versão: 2.1 (Termodinâmica Avançada)
"""

import numpy as np
from typing import Tuple, Optional
from ..core.gerenciador_estado import GerenciadorEstado
from ..core.solver_edp import SolverDiferencasFinitas
from ..core.constantes import (
    CALOR_ESPECIFICO_AR_PRESSAO_CONST, 
    CONSTANTE_GAS_AR_SECO, 
    PRESSAO_PADRAO, 
    GRAVIDADE_TERRA
)

class Termodinamica:
    """
    Classe responsável pela evolução das variáveis termodinâmicas.
    Gerencia conversões entre T, Theta e cálculos de estabilidade estática.
    """
    
    def __init__(self, gerenciador_estado: GerenciadorEstado, solver_edp: SolverDiferencasFinitas):
        """
        Inicializa o módulo de termodinâmica.
        """
        self.estado = gerenciador_estado
        self.edp = solver_edp
        
        # Constante Kappa (R/Cp) ~ 0.286
        self.kappa = CONSTANTE_GAS_AR_SECO / CALOR_ESPECIFICO_AR_PRESSAO_CONST
        
        # Coeficiente de difusão térmica horizontal
        self.coef_difusao_termica = 5.0e4 # m^2/s
        
        print(f"[Termodinamica] Inicializado. Kappa = {self.kappa:.4f}")

    def calcular_tendencia_temperatura_potencial(self, 
                                               theta: np.ndarray, 
                                               u: np.ndarray, 
                                               v: np.ndarray,
                                               omega: np.ndarray, 
                                               taxa_aquecimento_diabatico: np.ndarray,
                                               pressao: np.ndarray) -> np.ndarray:
        """
        Calcula a derivada temporal da temperatura potencial (dTheta/dt).
        
        Args:
            theta (arr): Temperatura Potencial (K). 3D.
            u, v (arr): Componentes do vento (m/s). 3D.
            omega (arr): Velocidade vertical em coordenadas de pressão (Pa/s) ou sigma_dot. 
                         Se for sigma system, precisa converter adequadamente.
                         Assumindo aqui w = d(sigma)/dt adimensional.
            taxa_aquecimento_diabatico (arr): Forçamento externo (K/s). Inclui radiação+latente.
            pressao (arr): Pressão em cada ponto 3D (Pa).
            
        Returns:
            dTheta/dt (K/s).
        """
        # 1. Advecção Horizontal: - (u * dTheta/dx + v * dTheta/dy)
        dtheta_dx = self.edp.gradiente_x(theta)
        dtheta_dy = self.edp.gradiente_y(theta)
        
        adveccao_h = -(u * dtheta_dx + v * dtheta_dy)
        
        # 2. Advecção Vertical
        # Em coordenadas sigma: - sigma_dot * dTheta/dsigma
        # Gradiente vertical calculado usando diferenças finitas na coluna
        # dTheta/dsigma
        dtheta_dsigma = self._calcular_gradiente_vertical_sigma(theta)
        
        # Assumindo 'omega' aqui como sendo sigma_dot (s-1)
        adveccao_v = -omega * dtheta_dsigma
        
        # 3. Termos Diabáticos (Fonte/Sumidouro de Calor)
        # Q_diabático já vem em K/s (temperatura absoluta).
        # Precisamos converter para taxa de aquecimento POTENCIAL.
        # dTheta = dT * (P0/P)^kappa
        # Logo dTheta_dt_diab = Q_diab * (P0/P)^kappa
        
        safe_pressao = np.maximum(pressao, 1.0) # Evitar divisão por zero (1 Pa min)
        fator_exner = (PRESSAO_PADRAO / safe_pressao) ** self.kappa
        termo_diabatico = taxa_aquecimento_diabatico * fator_exner
        
        # 4. Difusão Horizontal (Mistura turbulenta de sub-grade)
        # K * Laplaciano(Theta)
        difusao = self.coef_difusao_termica * self.edp.laplaciano_horizontal(theta)
        
        # Soma total
        dtheta_dt = adveccao_h + adveccao_v + termo_diabatico + difusao
        
        return dtheta_dt

    def _calcular_gradiente_vertical_sigma(self, campo: np.ndarray) -> np.ndarray:
        """
        Calcula derivada vertical d(Campo)/d(Sigma) usando diferenças centradas.
        Lida com as bordas (topo/base) usando diferenças unilaterais.
        
        Args:
            campo: Array 3D (n_niv, n_lat, n_lon).
        
        Returns:
            Array 3D com gradiente vertical.
        """
        niveis = self.estado.grade.niveis_sigma
        grad = np.zeros_like(campo)
        
        # Interior (k=1 até N-2)
        # dF/dSig = (F(k+1) - F(k-1)) / (Sig(k+1) - Sig(k-1))
        # Note que indices de numpy arrays crescem para baixo na lista geralmente?
        # Grade: index 0 (sup, sigma=1) -> index N (topo, sigma=0)
        # Ajuste conforme definição em grade.py
        
        # Diferenças simples entre camadas adjacentes
        # dSigma entre camadas (vetor 1D)
        # Para simplificar, assumimos espaçamento uniforme ou usamos np.gradient
        
        # Usando np.gradient ao longo do eixo 0 (vertical)
        # np.gradient retorna derivada baseada no espaçamento médio ou vetor de coordenadas
        
        # Importante: np.gradient aceita coordenadas variaveis
        grad = np.gradient(campo, niveis, axis=0)
        
        return grad

    def diagnostico_estabilidade_estatica(self, theta: np.ndarray) -> np.ndarray:
        """
        Calcula a Frequência de Brunt-Vaisala Quadrada (N^2).
        N^2 = (g / theta) * d(theta)/dz
        
        Se N^2 < 0: Atmosfera instável (convecção).
        Se N^2 > 0: Atmosfera estável (oscilações de gravidade).
        
        Args:
            theta: Temperatura Potencial (K).
            
        Returns:
            N^2 (s^-2).
        """
        # Precisamos de dTheta/dz.
        # Sabemos que z e sigma são relacionados.
        # d/dz = (d/dsigma) * (dsigma/dz)
        # Hidrostática: dsigma/dz approx - g * rho / ps ?
        # Ou simplesmente usar alturas geopotenciais aproximadas da grade.
        
        alturas = self.estado.grade.alturas_aproximadas # 1D array
        
        # dTheta/dz via numpy gradient usando array de alturas
        # Alturas aumentam com o índice (se topo for maior indice) ou vice-versa
        # Grade: Alturas 0 -> 80km.
        
        # Broadcasting alturas para 3D para gradiente
        # Mas gradient do numpy axis 0 funciona com vetor 1D de coordenadas
        dtheta_dz = np.gradient(theta, alturas, axis=0)
        
        # Evitar divisão por zero
        theta_seguro = np.maximum(theta, 1.0)
        
        n_squared = (GRAVIDADE_TERRA / theta_seguro) * dtheta_dz
        
        return n_squared

    def corrigir_instabilidade_convectiva(self, theta: np.ndarray) -> np.ndarray:
        """
        Ajuste Convectivo Estático (Dry Convective Adjustment).
        Se dTheta/dz < 0, mistura as camadas verticalmente para restaurar a neutralidade.
        Isso é uma parametrização simples de convecção seca.
        
        Nota: Esta é uma operação iterativa (bubble sort like) que conserva energia (entalpia).
        
        Args:
            theta: Temperatura Potencial (K).
            
        Returns:
            Theta ajustado (K).
        """
        # Implementação simplificada: Apenas verifica colunas e ajusta vizinhos instáveis
        # Um esquema completo iteraria até estabilidade total
        
        theta_ajustado = theta.copy()
        n_niv = theta.shape[0]
        
        # Varredura simples de baixo para cima (misturando instabilidades)
        # Assumindo index 0 = superfície (quente), index N = topo (frio potencial aumenta com altura)
        # Estável: Theta aumenta com altura. Theta(k+1 topo) > Theta(k base)
        
        for k in range(n_niv - 1):
            # Camada k (baixo) e k+1 (cima)
            # Se Theta_baixo > Theta_cima -> Instável! (Bolha quente sobe)
            
            instavel = theta_ajustado[k] > theta_ajustado[k+1]
            
            if np.any(instavel):
                # Mistura conservativa (média simples se massas iguais, senão ponderada)
                # Assumindo massas iguais dsigma constante para simplificar demo
                media = 0.5 * (theta_ajustado[k] + theta_ajustado[k+1])
                
                # Aplica onde instável
                theta_ajustado[k] = np.where(instavel, media, theta_ajustado[k])
                theta_ajustado[k+1] = np.where(instavel, media, theta_ajustado[k+1])
        
        return theta_ajustado

    def converter_para_temperatura_absoluta(self, theta: np.ndarray, pressao: np.ndarray) -> np.ndarray:
        """
        Converte Theta -> T.
        T = Theta * (P / P0)^kappa
        """
        return theta * (pressao / PRESSAO_PADRAO) ** self.kappa

    def converter_para_temperatura_potencial(self, temp: np.ndarray, pressao: np.ndarray) -> np.ndarray:
        """
        Converte T -> Theta.
        Theta = T * (P0 / P)^kappa
        """
        return temp * (PRESSAO_PADRAO / pressao) ** self.kappa

    def calcular_geopotencial_hidrostatico(self, temp_virtual: np.ndarray, 
                                         ps: np.ndarray) -> np.ndarray:
        """
        Calcula a altura geopotencial (Phi) integrando a equação hidrostática.
        dPhi = - R_d * T_v * d(ln p)
        
        Args:
            temp_virtual: Temperatura Virtual (considera umidade).
            ps: Pressão na superfície.
            
        Returns:
            Campo geopotencial 3D (Phi).
        """
        niveis = self.estado.grade.niveis_sigma
        phi = np.zeros_like(temp_virtual)
        
        # Phi na superfície (Phi_s) = Topografia * g
        # Aqui assumimos Phi_s = 0 ou pegamos da topografia do estado se disponível
        # phi[0,:,:] = self.estado.topografia * g ...
        
        # Integração de baixo para cima
        # Phi(k+1) - Phi(k) = - R * Tv_media * ln(p(k+1)/p(k))
        # p = sigma * ps
        # ln(p2/p1) = ln(sigma2/sigma1) (ps cancela)
        
        R = CONSTANTE_GAS_AR_SECO
        
        for k in range(len(niveis) - 1):
            # k base, k+1 acima
            sigma_base = niveis[k]
            sigma_topo = niveis[k+1]
            
            # Evitar log(0)
            if sigma_topo <= 0: sigma_topo = 1e-10
            
            d_ln_sigma = np.log(sigma_topo / sigma_base)
            
            # Temperatura média da camada
            tv_media = 0.5 * (temp_virtual[k] + temp_virtual[k+1])
            
            # dPhi = - R * Tv * dlnp
            # Como estamos subindo (k -> k+1, p diminui, dlnp negativo), dPhi positivo
            d_phi = -R * tv_media * d_ln_sigma
            
            phi[k+1] = phi[k] + d_phi
            
        return phi

# Fim do módulo termodinamica.py
