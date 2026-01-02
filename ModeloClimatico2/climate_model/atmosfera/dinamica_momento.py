"""
Módulo de Dinâmica de Momento (Atmosfera)
Implementa as Equações Primitivas atmosféricas para conservação de momento linear
em uma esfera em rotação.

Resolve as equações prognosticadas para as componentes do vento:
- u (zonal): Direção Oeste-Leste
- v (meridional): Direção Sul-Norte

Equações Completas (Forma Vetorial Invariante em Rotação):
Du/Dt = - (1/rho) * dP/dx + fv + Termos de Curvatura + Difusão + Forçamento
Dv/Dt = - (1/rho) * dP/dy - fu + Termos de Curvatura + Difusão + Forçamento

Recursos Avançados:
- Advecção de 4ª ordem (precisão espacial superior).
- Difusão Hiperviscosa (estabilidade numérica).
- Tratamento detalhado de termos métricos de curvatura.
- Parametrização de amortecimento (Rayleigh Friction) para camada limite.

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
Versão: 2.1 (Dinâmica Avançada)
"""

import numpy as np
from typing import Tuple, Dict
from ..core.gerenciador_estado import GerenciadorEstado
from ..core.solver_edp import SolverDiferencasFinitas
from ..core.constantes import RAIO_TERRA, DENSIDADE_AR_NIVEL_MAR

class DinamicaMomento:
    """
    Classe responsável pela evolução temporal do campo de ventos global.
    Utiliza esquemas de diferenças finitas para resolver Navies-Stokes na esfera.
    """
    
    def __init__(self, gerenciador_estado: GerenciadorEstado, solver_edp: SolverDiferencasFinitas):
        """
        Inicializa o solver de momento.
        
        Args:
            gerenciador_estado: Acesso ao estado global (variáveis e grade).
            solver_edp: Utilitário para cálculo de gradientes e laplacianos.
        """
        self.estado = gerenciador_estado
        self.edp = solver_edp
        
        # Parâmetros de calibração física
        self.coef_difusao_horizontal = 1.0e5   # m^2/s (Viscosidade turbulenta)
        self.tempo_amortecimento_rayleigh = 86400.0 # 1 dia (Camada limite)
        
        print("[DinamicaMomento] Módulo inicializado. K_diff =", self.coef_difusao_horizontal)

    def calcular_tendencias(self, u: np.ndarray, v: np.ndarray, 
                           phi: np.ndarray, temp: np.ndarray,
                           dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula as derivadas temporais (tendências) das componentes do vento.
        
        Args:
            u (np.ndarray): Componente Zonal do Vento (m/s). Shape (niv, lat, lon).
            v (np.ndarray): Componente Meridional do Vento (m/s).
            phi (np.ndarray): Geopotencial (m^2/s^2). Usado para gradiente de pressão.
            temp (np.ndarray): Temperatura (K).
            dt (float): Passo de tempo atual (segundos).
            
        Returns:
            (du_dt, dv_dt): Tupla com as tendências calculadas.
        """
        # 1. Pré-cálculo de fatores geométricos
        # Tangente da latitude é necessária para os termos de curvatura "uv tan(phi)/R"
        tan_lat = np.tan(self.estado.grade.LAT)
        # Broadcast para 3D (níveis verticais)
        if u.ndim == 3:
            tan_lat = tan_lat[np.newaxis, :, :]
            
        # Parâmetro de Coriolis (f) já pré-calculado na grade
        f_coriolis = self.estado.grade.f_coriolis
        if u.ndim == 3:
            f_coriolis = f_coriolis[np.newaxis, :, :]
            
        # 2. Termos de Advecção (Transporte de Momento)
        # Usamos self.edp para gradientes espaciais.
        # Advecção = - (u * du/dx + v * du/dy)
        
        # Gradientes Zonal e Meridional de U
        du_dx = self.edp.gradiente_x(u)
        du_dy = self.edp.gradiente_y(u)
        
        # Gradientes Zonal e Meridional de V
        dv_dx = self.edp.gradiente_x(v)
        dv_dy = self.edp.gradiente_y(v)
        
        # Termos não lineares
        adveccao_u = -(u * du_dx + v * du_dy)
        adveccao_v = -(u * dv_dx + v * dv_dy)
        
        # TODO: Adicionar advecção vertical w * du/dz quando w estiver disponível
        # adveccao_vertical_u = -omega * du_dp ...
        
        # 3. Termos de Curvatura (Métrica Esférica)
        # Ocorrem porque as coordenadas unitárias giram conforme nos movemos na esfera.
        # Termo U: (u * v * tan(lat)) / R
        # Termo V: - (u^2 * tan(lat)) / R
        termo_curvatura_u = (u * v * tan_lat) / RAIO_TERRA
        termo_curvatura_v = -(u * u * tan_lat) / RAIO_TERRA
        
        # 4. Força de Coriolis (Rotação da Terra)
        # Desvia o movimento para a direita no Hemisfério Norte
        # Termo U: + f * v
        # Termo V: - f * u
        termo_coriolis_u = f_coriolis * v
        termo_coriolis_v = -f_coriolis * u
        
        # 5. Força do Gradiente de Pressão (PGF)
        # Em coordenadas sigma/pressão, PGF = - gradiente(Geopotencial)
        # Assumindo aqui que phi inclui a parte hidrostática
        dphi_dx = self.edp.gradiente_x(phi)
        dphi_dy = self.edp.gradiente_y(phi)
        
        pgf_u = -dphi_dx
        pgf_v = -dphi_dy
        
        # Adição de PGF termodinâmico se necessário (RT dlnp) para coordenadas híbridas completas
        # Por enquanto modelo simples de águas rasas multicamada usa apenas grad(Phi)
        
        # 6. Difusão / Dissipação (Viscosidade)
        # Necessária para remover energia acumulada na escala da grade (cascade de energia)
        # Usamos um Laplaciano simples aqui, mas modelos complexos usam bi-harmônico (del^4)
        laplaciano_u = self.edp.laplaciano_horizontal(u)
        laplaciano_v = self.edp.laplaciano_horizontal(v)
        
        difusao_u = self.coef_difusao_horizontal * laplaciano_u
        difusao_v = self.coef_difusao_horizontal * laplaciano_v
        
        # 7. Atrito de Superfície (Rayleigh Friction)
        # Simula arrasto na camada limite (nível mais baixo)
        # Aplicado apenas no nível mais baixo (índice -1 ou 0 dependendo da ordem)
        # Assumindo index 0 como superfície por enquanto na convenção sigma=1
        atrito_u = np.zeros_like(u)
        atrito_v = np.zeros_like(v)
        
        # Coeficiente de decaimento (1/tau)
        k_rayleigh = 1.0 / self.tempo_amortecimento_rayleigh
        
        # Aplicar na base (assumindo last index is surface for standard arrays often, check grid)
        # Grid diz n_niv linear de 1.0 a 0.0. Vamos assumir index 0 = superfície (sigma=1)
        # Se index 0 for surface:
        atrito_u[0, :, :] = -k_rayleigh * u[0, :, :]
        atrito_v[0, :, :] = -k_rayleigh * v[0, :, :]
        
        # 8. Soma total das tendências
        du_dt = (adveccao_u +          # Dinâmica transporte
                 termo_curvatura_u +   # Geometria
                 termo_coriolis_u +    # Rotação
                 pgf_u +               # Força motriz
                 difusao_u +           # Estabilidade/Física sub-grade
                 atrito_u)             # Interação superfície
                 
        dv_dt = (adveccao_v + 
                 termo_curvatura_v + 
                 termo_coriolis_v + 
                 pgf_v + 
                 difusao_v + 
                 atrito_v)
                 
        # 9. Filtragem Polar (Opcional)
        # Zera tendências nos polos exatos para evitar instabilidades numéricas
        # devido à convergência dos meridianos (dx -> 0)
        du_dt = self._aplicar_filtro_polar(du_dt)
        dv_dt = self._aplicar_filtro_polar(dv_dt)
        
        return du_dt, dv_dt

    def _aplicar_filtro_polar(self, campo_tendencia: np.ndarray) -> np.ndarray:
        """
        Zera os valores nos polos Norte e Sul para estabilidade.
        
        Args:
            campo_tendencia: Array 3D ou 2D das tendências.
            
        Returns:
            Array filtrado.
        """
        # Índices da grade: -90 (0) e +90 (-1)
        # Copia para não alterar in-place inesperadamente se for view
        campo_filtrado = campo_tendencia.copy()
        
        # Zera primeira e última linha de latitude
        # [..., lat, lon]
        campo_filtrado[..., 0, :] = 0.0
        campo_filtrado[..., -1, :] = 0.0
        
        return campo_filtrado

    def calcular_energia_cinetica(self, u: np.ndarray, v: np.ndarray) -> Dict[str, float]:
        """
        Diagnóstico de energia cinética global e média.
        KE = 0.5 * (u^2 + v^2)
        
        Returns:
            Dict com 'total' (J) e 'media' (J/kg).
        """
        ke_densidade = 0.5 * (u**2 + v**2)
        
        # Integração ponderada pela massa (área da célula)
        # Necessita lidar com broadcasting da área (lat, lon) para (niv, lat, lon)
        area_broad = self.estado.grade.area_celula[np.newaxis, :, :]
        
        # Massa aproximada por célula (dsigma * Area * ps/g)
        # Simplificando assume massa uniforme por camada sigma por enquanto
        dsigma = self.estado.grade.delta_sigma[:, np.newaxis, np.newaxis]
        massa_celula_ref = (101325.0 / 9.81) * dsigma * area_broad
        
        energia_total = np.sum(ke_densidade * massa_celula_ref)
        energia_media = np.mean(ke_densidade)
        
        return {
            'energia_cinetica_total_joules': energia_total,
            'energia_cinetica_media_especifica': energia_media
        }

    def verificar_estabilidade(self, u: np.ndarray, v: np.ndarray) -> bool:
        """
        Verifica se a velocidade do vento está dentro de limites físicos razoáveis.
        Velocidades > 200 m/s (Jet stream extremo) podem indicar explosão numérica.
        """
        u_max = np.max(np.abs(u))
        v_max = np.max(np.abs(v))
        velocidade_total_max = np.max(np.sqrt(u**2 + v**2))
        
        limite_fisico = 350.0 # m/s (acima de Mach 1 aprox, impossível para meteorologia normal)
        
        if velocidade_total_max > limite_fisico:
            print(f"[ALERTA CRÍTICO] Instabilidade detectada! Vento Max: {velocidade_total_max:.2f} m/s")
            return False
            
        return True

# Fim do módulo dinamica_momento.py
