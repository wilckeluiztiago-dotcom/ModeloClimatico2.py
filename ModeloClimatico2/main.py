"""
Script Principal de Execução: Modelo Climático Global (MCG)
Integrador Numérico de Alta Ordem e Saída de Precisão.

Atualizações v2.2:
- Integrador temporal Runge-Kutta 4ª Ordem (RK4).
- Sistema de Diagnóstico com precisão de 6 dígitos.
- Geração automática de gráficos.

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
"""

import sys
import os
import time
import numpy as np
from datetime import datetime, timedelta
from typing import Dict

# Adiciona diretório local ao path
sys.path.append(os.getcwd())

# Importação dos Módulos
from climate_model.core.constantes import RAIO_TERRA
from climate_model.core.grade import Grade, ConfigGrade
from climate_model.core.config_tempo import ConfigTempo, GerenciadorTempo
from climate_model.core.gerenciador_estado import GerenciadorEstado
from climate_model.core.solver_edp import SolverDiferencasFinitas

# Física
from climate_model.atmosfera.dinamica_momento import DinamicaMomento
from climate_model.atmosfera.dinamica_continuidade import DinamicaContinuidade
from climate_model.atmosfera.termodinamica import Termodinamica
from climate_model.atmosfera.radiacao_solar import RadiacaoSolar
from climate_model.atmosfera.radiacao_terrestre import RadiacaoTerrestre
from climate_model.terra.topografia import Topografia
from climate_model.analise.visualizador import PlotadorClimatico

# Utilitário para cálculo de tendências (Functor para RK4)
class CalculadoraTendencias:
    """Encapsula o cálculo de todas as derivadas temporais dY/dt."""
    def __init__(self, estado, modulos, dt_base):
        self.estado = estado
        self.mods = modulos
        self.dt = dt_base
        
    def calcular(self, estado_vals: Dict[str, np.ndarray], tempo_atual: float) -> Dict[str, np.ndarray]:
        """
        Retorna dicionário de tendências { 'var': dVar/dt }.
        Args:
            estado_vals: Dicionário com snapshots das variáveis { 'u': arr, 'v': arr ... }
            tempo_atual: Simulação time
        """
        # Extrair variáveis do snapshot
        u = estado_vals['u']
        v = estado_vals['v']
        theta = estado_vals['theta']
        ps = estado_vals['ps']
        qv = estado_vals['qv']
        
        # 0. Reconstrução de variáveis diagnósticas básicas
        # Pressão 3D
        n_niv = self.estado.grade.config.n_niv
        pres_3d = np.zeros_like(theta)
        sigma = self.estado.grade.niveis_sigma
        for k in range(n_niv):
            pres_3d[k] = sigma[k] * ps
            
        # 1. Radiação (Frequentemente mantida fixa durante sub-steps RK4 por custo, mas aqui recalculamos ou pegamos cache)
        # Vamos recalcular apenas a cada timestep grande, não no substep, para eficiência.
        # Assumindo que tax_aq_tot é passado ou armazenado externamente. 
        # Para Rk4 puro, deveria recalcular, mas radiação é cara. Vamos usar aquecimento "persistente" deste passo.
        taxa_aquecimento = estado_vals.get('forcing_heat', np.zeros_like(theta))
        
        # 2. Dinâmica
        # Momento
        # Phi (Geopotencial) precisa ser calculado
        # Phi = integrar hidrostática T_virt. 
        # Vamos simplificar usando apenas Theta para termo gradiente, ou chamar modulo termo se possivel
        # O modulo termo tem calcular_geopotencial_hidrostatico.
        phi = self.mods['termo'].calcular_geopotencial_hidrostatico(theta, ps)
        
        du, dv = self.mods['momento'].calcular_tendencias(u, v, phi, theta, self.dt)
        
        # Continuidade
        dps_dt = self.mods['continuidade'].calcular_tendencia_pressao_superficie(u, v, ps)
        
        # Velocidade Vertical
        omega_dot, _ = self.mods['continuidade'].calcular_velocidade_vertical(u, v, ps, dps_dt)
        
        # Termodinâmica
        dtheta = self.mods['termo'].calcular_tendencia_temperatura_potencial(
            theta, u, v, omega_dot, taxa_aquecimento, pres_3d
        )
        
        # Advecção de traçadores (ex: QV)
        # dqv = mod_ocean.adveccao(qv)... (usando logica similar)
        dqv = np.zeros_like(qv) # Placeholder
        
        return {
            'u': du,
            'v': dv,
            'ps': dps_dt,
            'theta': dtheta,
            'qv': dqv
        }

def passo_rk4(calculadora: CalculadoraTendencias, estado_atual: Dict[str, np.ndarray], dt: float, tempo: float) -> Dict[str, np.ndarray]:
    """
    Executa um passo de integração RK4 Clássico.
    k1 = f(y, t)
    k2 = f(y + 0.5*dt*k1, t + 0.5*dt)
    k3 = f(y + 0.5*dt*k2, t + 0.5*dt)
    k4 = f(y + dt*k3, t + dt)
    y_next = y + (dt/6) * (k1 + 2k2 + 2k3 + k4)
    """
    vars_prognosticas = ['u', 'v', 'ps', 'theta', 'qv']
    
    # K1
    k1_dict = calculadora.calcular(estado_atual, tempo)
    
    # Prepara estado para K2
    estado_k2 = estado_atual.copy()
    for v in vars_prognosticas:
        estado_k2[v] = estado_atual[v] + 0.5 * dt * k1_dict[v]
        
    k2_dict = calculadora.calcular(estado_k2, tempo + 0.5*dt)
    
    # Prepara estado para K3
    estado_k3 = estado_atual.copy()
    for v in vars_prognosticas:
        estado_k3[v] = estado_atual[v] + 0.5 * dt * k2_dict[v]
        
    k3_dict = calculadora.calcular(estado_k3, tempo + 0.5*dt)
    
    # Prepara estado para K4
    estado_k4 = estado_atual.copy()
    for v in vars_prognosticas:
        estado_k4[v] = estado_atual[v] + dt * k3_dict[v]
        
    k4_dict = calculadora.calcular(estado_k4, tempo + dt)
    
    # Combinação Final
    novo_estado = {}
    for v in vars_prognosticas:
        delta = (dt / 6.0) * (k1_dict[v] + 2.0*k2_dict[v] + 2.0*k3_dict[v] + k4_dict[v])
        novo_estado[v] = estado_atual[v] + delta
        
    # Copia variáveis não prognosticadas (forcing, estáticas)
    for k, val in estado_atual.items():
        if k not in vars_prognosticas:
            novo_estado[k] = val
            
    return novo_estado

def principal():
    print("=== Iniciando Modelo Climático Avançado (RK4 + High Precision) ===")
    
    # 1. Configuração
    config_grade = ConfigGrade(n_lat=30, n_lon=60, n_niv=5, altura_topo=30000.0)
    grade = Grade(config_grade, RAIO_TERRA)
    dt = 60.0 # 1 minuto (Reduzido para estabilidade inicial)
    config_tempo = ConfigTempo(datetime(2025,1,1), datetime(2025,1,1, 2, 0), dt) # 2 horas
    tempo = GerenciadorTempo(config_tempo)
    estado = GerenciadorEstado(grade)
    viz = PlotadorClimatico()
    
    # 2. Estados
    estado.alocar_variavel("u", "3d", "m/s", "Vento Zonal")
    estado.alocar_variavel("v", "3d", "m/s", "Vento Meridional")
    estado.alocar_variavel("theta", "3d", "K", "Temperatura Potencial", valor_inicial=300.0)
    estado.alocar_variavel("ps", "2d", "Pa", "Pressão Superficial", valor_inicial=101325.0)
    estado.alocar_variavel("qv", "3d", "kg/kg", "Vapor")
    
    # Perturbação inicial (Jato zonal)
    lat = grade.lat_rad
    u_jet = 20.0 * np.exp(-((lat - np.deg2rad(45.0))**2)/(2 * np.deg2rad(10.0)**2)) # Reduzido amplitude
    # expandir para 3D
    u_3d = np.zeros_like(estado.obter("u"))
    for k in range(config_grade.n_niv):
        u_3d[k] = u_jet[:, np.newaxis] * (1.0 - k/config_grade.n_niv) # Mais forte em cima
    estado.atualizar("u", u_3d)
    
    # Topografia
    mod_topo = Topografia(grade)
    elev, _ = mod_topo.gerar_topografia_sintetica()
    estado.alocar_variavel("elevacao", "2d", "m", "Topografia")
    estado.atualizar("elevacao", elev)
    
    # 3. Módulos
    solv = SolverDiferencasFinitas(grade, ordem=4)
    mods = {
        'momento': DinamicaMomento(estado, solv),
        'continuidade': DinamicaContinuidade(estado, solv),
        'termo': Termodinamica(estado, solv),
        'rad_sol': RadiacaoSolar(estado),
        'rad_terr': RadiacaoTerrestre(estado)
    }
    
    calc_tendencias = CalculadoraTendencias(estado, mods, dt)
    
    # Histórico para plotagem
    hist_u_max = []
    hist_ps_med = []
    hist_tempos = []
    
    print(f"{'Passo':<6} | {'Tempo Simulado':<20} | {'U_max (m/s)':<15} | {'Ps Media (Pa)':<15} | {'T Pot Media (K)':<15}")
    print("-" * 85)
    
    # 4. Loop
    while not tempo.terminou():
        # Prepara dicionário de estado atual (Snapshot)
        snapshot = {
            'u': estado.obter('u'),
            'v': estado.obter('v'),
            'theta': estado.obter('theta'),
            'ps': estado.obter('ps'),
            'qv': estado.obter('qv'),
            # Forcing (Radiação) calculada a cada passo para simplificar fluxo RK4
            'forcing_heat': np.zeros_like(estado.obter('theta')) 
        }
        
        # --- passo de Radiação (Forcing Lento) ---
        # Calculamos aqui e passamos como constante para o RK4 deste passo
        # Em modelo real, isso roda com dt maior.
        dia = tempo.config.tempo_atual.timetuple().tm_yday
        hora = tempo.config.tempo_atual.hour
        # Mock inputs
        cld = np.zeros_like(snapshot['theta'])
        oz = np.ones_like(snapshot['theta']) * 1e-6
        # Radiações
        q_sol, _ = mods['rad_sol'].executar_passo_radiacao(dia, hora, cld, oz, snapshot['qv'], np.ones_like(snapshot['theta'])*1000)
        # q_lw precisa de T real e P real, estimar...
        # simplificação: forcing_heat apenas solar por enquanto para teste
        snapshot['forcing_heat'] = q_sol
        
        # --- Integração RK4 ---
        novo_snapshot = passo_rk4(calc_tendencias, snapshot, dt, 0.0)
        
        # Aplicação de Filtro Shapiro (Passa-baixa para estabilidade)
        for var in ['u', 'v', 'theta']:
            novo_snapshot[var] = solv.filtro_shapiro(novo_snapshot[var], ordem=2, intensidade=0.1)
            
        # Limitar Pressão
        novo_snapshot['ps'] = np.maximum(novo_snapshot['ps'], 80000.0) # Limite inferior físico
        
        # Atualizar Estado Global
        estado.atualizar('u', novo_snapshot['u'])
        estado.atualizar('v', novo_snapshot['v'])
        estado.atualizar('ps', novo_snapshot['ps'])
        estado.atualizar('theta', novo_snapshot['theta'])
        
        # --- Saída e Diagnóstico ---
        if tempo.config.passos_executados % 10 == 0:
            u_max = np.max(np.abs(novo_snapshot['u']))
            ps_med = np.mean(novo_snapshot['ps'])
            th_med = np.mean(novo_snapshot['theta'])
            
            hist_u_max.append(u_max)
            hist_ps_med.append(ps_med)
            hist_tempos.append(tempo.config.passos_executados * dt)
            
            t_str = str(tempo.config.tempo_atual)
            print(f"{tempo.config.passos_executados:<6} | {t_str:<20} | {u_max:15.6f} | {ps_med:15.6f} | {th_med:15.6f}")
            
        tempo.avancar()
        
    print("-" * 85)
    print("Simulação concluída. Gerando gráficos...")
    
    # 5. Visualização Final
    viz.plotar_diagnosticos_globais(
        {'Vento Maximo (m/s)': hist_u_max, 'Pressao Media Global (Pa)': hist_ps_med},
        hist_tempos
    )
    
    # Plotar mapas finais
    lons, lats = grade.LON, grade.LAT
    viz.plotar_campo_2d(estado.obter('u'), lats, lons, "Vento Zonal Final", "m/s", "Final", nivel_idx=0)
    viz.plotar_campo_2d(estado.obter('v'), lats, lons, "Vento Meridional Final", "m/s", "Final", nivel_idx=0)
    viz.plotar_campo_2d(estado.obter('ps'), lats, lons, "Pressao Superficie Final", "Pa", "Final")
    viz.plotar_campo_2d(estado.obter('theta'), lats, lons, "Temperatura Potencial Surface", "K", "Final", nivel_idx=0)
    viz.plotar_campo_2d(estado.obter('theta'), lats, lons, "Temperatura Potencial Mid-Atm", "K", "Final", nivel_idx=2)
    viz.plotar_campo_2d(estado.obter('qv'), lats, lons, "Umidade Especifica", "kg/kg", "Final", nivel_idx=0)
    viz.plotar_campo_2d(estado.obter('elevacao'), lats, lons, "Topografia", "m", "Estatica")

if __name__ == "__main__":
    principal()
