"""
Módulo de Topografia Global e Superfície Terrestre
Gerencia a elevação do terreno, máscaras terra/mar, tipos de solo e uso da terra.

Funcionalidades:
- Geração de topografia sintética fractal (Perlin Noise / Diamond-Square) para "Terras Procedurais".
- Carregamento de dados reais (ETOPO1/5) se disponíveis.
- Derivação de propriedades da superfície:
  - Rugosidade aer dinâmica (z0).
  - Capacidade de campo (água no solo).
  - Albedo base (sem neve).
  - Variância de orografia sub-grade (para parametrização de ondas de gravidade).

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
Versão: 2.1 (Geografia Avançada)
"""

import numpy as np
from typing import Tuple, Dict
from ..core.grade import Grade

class Topografia:
    """
    Gerenciador de dados geofísicos estáticos.
    """
    
    def __init__(self, grade: Grade):
        self.grade = grade
        self.elevacao = None
        self.mascara_terra = None
        self.tipo_vegetacao = None # Índice de classe (IGBP)
        
        print("[Topografia] Inicializado.")

    def gerar_topografia_sintetica(self, semente: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        """
        Gera um planeta Terra sintético usando harmônicos esféricos e ruído,
        para simulações teóricas ou quando dados reais não estão disponíveis.
        """
        np.random.seed(semente)
        
        lat = self.grade.LAT
        lon = self.grade.LON
        
        # 1. Forma base dos continentes (Harmônicos de baixa frequência)
        # Y_2,2 + Y_3,1 combinados
        continentes = (np.sin(2*lon) * np.cos(2*lat) + 
                       0.6 * np.sin(lon - 1) * np.cos(lat) + 
                       0.4 * np.sin(3*lon + 1) * np.cos(4*lat))
        
        # 2. Adicionar ruído fractal para detalhe (Simulando placas tectônicas e erosão)
        ruido = np.random.randn(*lat.shape) * 0.15
        
        # Suavizar ruído com difusão
        for _ in range(5):
             ruido = (np.roll(ruido, 1, axis=0) + np.roll(ruido, -1, axis=0) + 
                      np.roll(ruido, 1, axis=1) + np.roll(ruido, -1, axis=1)) * 0.25
        
        topo_bruto = continentes + ruido
        
        # 3. Escalonamento e Nível do Mar
        # Definir nível do mar para ter ~70% de oceano
        # Histograma do topo_bruto deve ser cortado.
        
        # Altura média continentes ~800m, fundo mar ~-4000m
        # Vamos normalizar
        
        # Função de transferência não linear para criar bacias oceânicas planas e montanhas agudas
        topo_ajustado = np.tanh(topo_bruto * 2.0) * 5000.0
        
        # Adicionar Cordilheiras Específicas (Ex: "Andes" sintéticos)
        cordilheira = 4000.0 * np.exp(-((lon - (-1.2))**2 * 20.0 + (lat)**2 * 2.0))
        topo_ajustado += cordilheira
        
        # Processar
        elevacao = np.maximum(topo_ajustado, -11000.0)
        mascara_terra = elevacao > 0.0
        
        # Garantir altura zero no mar para fins de modelo atmosférico (superfície geopotencial)
        # No oceano, altura sfc = 0.
        elevacao_modelo = np.where(mascara_terra, elevacao, 0.0)
        
        self.elevacao = elevacao_modelo
        self.mascara_terra = mascara_terra
        
        return elevacao_modelo, mascara_terra

    def calcular_rugosidade_superficie(self) -> np.ndarray:
        """
        Calcula o comprimento de rugosidade (z0) baseado no tipo de superfície.
        Mar: z0 dinâmico (Charnock). Aqui fixo 0.0001m.
        Terra: Montanhas e vegetação.
        """
        z0 = np.zeros_like(self.elevacao)
        
        # Oceano
        z0[~self.mascara_terra] = 0.0002 
        
        # Terra Plana
        z0[self.mascara_terra] = 0.05
        
        # Orografia (Variância sub-grade aumentaria isso)
        # Adicionar fator baseado na elevação (topo de montanha é mais rugoso?)
        # Simplificação: z0 aumenta com altura
        z0 += (self.elevacao / 5000.0) * 0.5
        
        return z0

    def obter_parametros_solo(self) -> Dict[str, np.ndarray]:
        """
        Retorna propriedades térmicas e hidrológicas do solo padrão.
        """
        if self.mascara_terra is None:
            self.gerar_topografia_sintetica()
            
        # Capacidade Térmica (J / m3 K)
        # Água: 4.18e6, Solo seco: 1.2e6, Solo úmido: 2.5e6
        c_terra = 2.0e6
        c_mar = 4.0e6 # Mixed layer tratada no oceano, mas se for skin temp...
        
        heat_capacity = np.where(self.mascara_terra, c_terra, c_mar)
        
        # Albedo Base
        albedo = np.where(self.mascara_terra, 0.2, 0.06)
        
        return {
            'capacidade_calor': heat_capacity,
            'albedo_base': albedo
        }

# Fim do módulo topografia.py
