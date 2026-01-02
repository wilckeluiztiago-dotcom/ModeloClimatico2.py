"""
Módulo de Sistema de Malha (Grade)
Define a geometria esférica, topologia e a discretização espacial do modelo climático global.
Este módulo é fundamental para todas as operações de campo vetorial e escalar.

Suporta:
- Grades de latitude-longitude regulares.
- Coordenadas verticais híbridas sigma-pressão.
- Cálculo de métricas de curvatura para operadores diferenciais em geometria esférica.
- Conversões de coordenadas (Esférica <-> Cartesiana).
- Utilitários de interpolação e verificação de limites.

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
Versão: 2.0 (Alta Complexidade)
"""

import numpy as np
import math
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, Any

# Constantes locais para uso geométrico
PI = 3.14159265358979323846
DOIS_PI = 2.0 * PI
MEIO_PI = 0.5 * PI
GRAUS_PARA_RAD = PI / 180.0
RAD_PARA_GRAUS = 180.0 / PI

@dataclass
class ConfigGrade:
    """
    Configuração para a geração da grade computacional.
    
    Atributos:
        n_lat (int): Número de pontos de grade na direção latitudinal (meridional).
                     Deve ser preferencialmente par para evitar ponto no polo se desejado,
                     ou ímpar para incluir o equador.
        n_lon (int): Número de pontos de grade na direção longitudinal (zonal).
        n_niv (int): Número de níveis verticais na atmosfera.
        altura_topo (float): Altura geopotencial aproximada do topo do modelo em metros.
        tipo_grade (str): Identificador do tipo de grade (ex: 'regular', 'gaussiana').
                          Por padrão 'regular' (espaçamento constante).
    """
    n_lat: int
    n_lon: int
    n_niv: int
    altura_topo: float = 80000.0
    tipo_grade: str = "regular"
    
    def validar(self):
        """Valida os parâmetros de configuração da grade."""
        if self.n_lat < 2:
            raise ValueError("n_lat deve ser pelo menos 2.")
        if self.n_lon < 4:
            raise ValueError("n_lon deve ser pelo menos 4.")
        if self.n_niv < 1:
            raise ValueError("n_niv deve ser pelo menos 1.")
        if self.altura_topo <= 0:
            raise ValueError("Altura do topo deve ser positiva.")
        print(f"[ConfigGrade] Configuração validada: {self.n_lat}x{self.n_lon}x{self.n_niv}")

class Grade:
    """
    Classe principal que representa a malha computacional do modelo climático.
    Armazena coordenadas, fatores de escala métricos e máscaras.
    """
    
    def __init__(self, config: ConfigGrade, raio: float = 6371000.0):
        """
        Inicializa a grade com base na configuração fornecida.
        
        Args:
            config (ConfigGrade): Objeto contendo os parâmetros da grade.
            raio (float): Raio médio planetário em metros (padrão Terra: 6371km).
        """
        config.validar()
        self.config = config
        self.raio = raio
        
        # Atributos de Coordenadas (serão preenchidos nos métodos de inicialização)
        self.lat_graus: np.ndarray = None
        self.lon_graus: np.ndarray = None
        self.lat_rad: np.ndarray = None
        self.lon_rad: np.ndarray = None
        
        # Malhas 2D (Meshgrids) para facilitar operações vetorizadas
        self.LON: np.ndarray = None # Longitude em radianos (lat, lon)
        self.LAT: np.ndarray = None # Latitude em radianos (lat, lon)
        
        # Coordenadas Verticais
        self.niveis_sigma: np.ndarray = None
        self.alturas_aproximadas: np.ndarray = None
        self.delta_sigma: np.ndarray = None
        
        # Termos Métricos e Geométricos
        self.dlat: float = 0.0
        self.dlon: float = 0.0
        self.dx: np.ndarray = None # Distância zonal métrica varia com latitude
        self.dy: np.ndarray = None # Distância meridional métrica
        self.area_celula: np.ndarray = None
        self.f_coriolis: np.ndarray = None
        self.beta_param: np.ndarray = None # Derivada de f em y (df/dy)
        
        # Métricas inversas pré-calculadas para performance
        self.inv_dx: np.ndarray = None
        self.inv_dy: np.ndarray = None
        self.inv_raio: float = 1.0 / self.raio
        
        # Inicialização sequencial
        self._construir_grade_horizontal()
        self._construir_grade_vertical()
        self._calcular_metricas_esfericas()
        self._calcular_parametros_dinamicos()
        
        print("[Grade] Sistema de grade inicializado com sucesso.")

    def _construir_grade_horizontal(self):
        """
        Gera os arrays de coordenadas de latitude e longitude baseados
        nos parâmetros de resolução.
        
        Observação:
        - A latitude vai de -90 (Polo Sul) a +90 (Polo Norte).
        - A longitude vai de -180 a +180 (ou 0 a 360), cobrindo o globo.
        """
        # Criação dos vetores 1D
        if self.config.tipo_grade == 'regular':
            # Espaçamento uniforme (Cell-centered para evitar polos exatos)
            dy = 180.0 / self.config.n_lat
            self.lat_graus = np.linspace(-90.0 + dy/2, 90.0 - dy/2, self.config.n_lat)
            # endpoint=False para longitude pois -180 e 180 são o mesmo ponto (ciclico)
            self.lon_graus = np.linspace(-180.0, 180.0, self.config.n_lon, endpoint=False)
        else:
            raise NotImplementedError(f"Tipo de grade '{self.config.tipo_grade}' não implementado.")
            
        # Conversão para radianos
        self.lat_rad = np.deg2rad(self.lat_graus)
        self.lon_rad = np.deg2rad(self.lon_graus)
        
        # Passos da grade (Assumindo regularidade)
        self.dlat = abs(self.lat_rad[1] - self.lat_rad[0])
        self.dlon = abs(self.lon_rad[1] - self.lon_rad[0])
        
        # Criação das malhas 2D (Broadcasting)
        # Indexação 'ij': (lat, lon) -> (n_lat, n_lon)
        self.LON, self.LAT = np.meshgrid(self.lon_rad, self.lat_rad)
        
        # Verificação de integridade
        assert self.LON.shape == (self.config.n_lat, self.config.n_lon)
        assert self.LAT.shape == (self.config.n_lat, self.config.n_lon)

    def _construir_grade_vertical(self):
        """
        Define a discretização vertical da atmosfera usando coordenadas Sigma.
        Sigma = p / ps (pressão / pressão superfície).
        
        Nível 0: Superfície (Sigma = 1.0)
        Nível N: Topo (Sigma = 0.0)
        """
        # Distribuição linear simples para começar
        # Poderia ser logarítmica ou concentrada na camada limite
        self.niveis_sigma = np.linspace(1.0, 0.0, self.config.n_niv)
        
        # Espessura das camadas (delta sigma)
        # Importante para integração vertical da equação hidrostática
        # d_sigma[k] = sigma[k] - sigma[k+1] (aprox)
        self.delta_sigma = np.zeros(self.config.n_niv)
        # Implementação simples de diferenças
        # Note: Esta definição precisa ser consistente com o esquema numérico
        # Usaremos diff com append para manter o shape
        self.delta_sigma[:-1] = self.niveis_sigma[:-1] - self.niveis_sigma[1:]
        self.delta_sigma[-1] = self.niveis_sigma[-1] # Última camada até zero
        
        # Alturas aproximadas baseadas na atmosfera padrão (escala altura H ~ 7km)
        # z = -H * ln(sigma)
        altura_escala = 7000.0
        # Adicionar epsilon para evitar log(0) no topo
        sigma_seguro = np.maximum(self.niveis_sigma, 1e-10)
        self.alturas_aproximadas = -altura_escala * np.log(sigma_seguro)
        
        # Ajuste para bater com o topo configurado se necessário (rescaling simples)
        altura_max_calc = np.max(self.alturas_aproximadas)
        if altura_max_calc > 0:
            fator = self.config.altura_topo / altura_max_calc
            self.alturas_aproximadas *= fator

    def _calcular_metricas_esfericas(self):
        """
        Calcula os fatores métricos dependentes da curvatura da Terra.
        Isso inclui:
        - Cosseno e Seno da latitude.
        - dx (distância longitudinal) = R * cos(lat) * dlon
        - dy (distância latitudinal) = R * dlat
        - Área da célula = dx * dy
        """
        self.cos_lat = np.cos(self.LAT)
        self.sin_lat = np.sin(self.LAT)
        
        # Correção para evitar divisão por zero nos polos exatos (+- 90 graus)
        # Se cos(lat) for muito pequeno, fixamos em epsilon
        epsilon = 1.0e-12
        self.cos_lat = np.where(np.abs(self.cos_lat) < epsilon, epsilon, self.cos_lat)
        
        # Distâncias físicas locais na esfera
        # dx varia com a latitude (converge nos polos)
        self.dx = self.raio * self.cos_lat * self.dlon
        
        # dy é constante em latitude na grade regular
        self.dy = np.full_like(self.dx, self.raio * self.dlat)
        
        # Métricas Inversas (útil para solvers para evitar divisões repetidas)
        self.inv_dx = 1.0 / self.dx
        self.inv_dy = 1.0 / self.dy
        
        # Área da Célula de Grade (dA)
        # Importante para integrações globais (massa total, energia total)
        self.area_celula = self.dx * self.dy
        
        # Área total (verificação)
        area_total_calc = np.sum(self.area_celula)
        area_total_teorica = 4.0 * PI * self.raio**2
        erro_area = abs(area_total_calc - area_total_teorica) / area_total_teorica
        if erro_area > 0.01:
            print(f"[Aviso] Erro na área da grade > 1%: {erro_area:.4%}. Verifique a resolução.")

    def _calcular_parametros_dinamicos(self):
        """
        Calcula parâmetros dinâmicos dependentes da grade, como o parâmetro de Coriolis.
        f = 2 * Omega * sin(lat)
        beta = df/dy = (2 * Omega * cos(lat)) / R
        """
        VELOCIDADE_ANGULAR_TERRA = 7.2921e-5 # rad/s
        
        self.f_coriolis = 2.0 * VELOCIDADE_ANGULAR_TERRA * self.sin_lat
        
        # Parâmetro Beta (variação latitudinal de Coriolis, importante para ondas de Rossby)
        self.beta_param = (2.0 * VELOCIDADE_ANGULAR_TERRA * self.cos_lat) * self.inv_raio

    def obter_coordenadas_cartesianas(self, lat_idx: int, lon_idx: int, alt: float = 0.0) -> Tuple[float, float, float]:
        """
        Converte coordenadas de grade (índices) para Descartes (X, Y, Z).
        Útil para visualização 3D.
        
        Args:
            lat_idx: Índice da latitude.
            lon_idx: Índice da longitude.
            alt: Altitude acima da superfície em metros.
            
        Returns:
            Tuple (x, y, z) em metros.
        """
        lat_r = self.lat_rad[lat_idx]
        lon_r = self.lon_rad[lon_idx]
        r = self.raio + alt
        
        x = r * math.cos(lat_r) * math.cos(lon_r)
        y = r * math.cos(lat_r) * math.sin(lon_r)
        z = r * math.sin(lat_r)
        
        return x, y, z

    def obter_vizinhos(self, lat_idx: int, lon_idx: int) -> Dict[str, Tuple[int, int]]:
        """
        Retorna os índices dos vizinhos (Norte, Sul, Leste, Oeste).
        Lida com periodicidade em longitude e limites em latitude.
        
        Args:
            lat_idx: Índice atual J
            lon_idx: Índice atual I
            
        Returns:
            Dict com chaves 'n', 's', 'l', 'o' e tuplas de índices.
        """
        # Periodicidade Zonal (Leste-Oeste)
        lon_leste = (lon_idx + 1) % self.config.n_lon
        lon_oeste = (lon_idx - 1) % self.config.n_lon
        
        # Limites Meridionais (Norte-Sul)
        # Opções: Fixar no limite (Clamping) ou Tratamento especial Polar (não implementado full)
        lat_norte = min(lat_idx + 1, self.config.n_lat - 1)
        lat_sul = max(lat_idx - 1, 0)
        
        return {
            'n': (lat_norte, lon_idx),
            's': (lat_sul, lon_idx),
            'l': (lat_idx, lon_leste),
            'o': (lat_idx, lon_oeste)
        }

    def verificar_limites_estabilidade(self, dt: float, u_max: float) -> bool:
        """
        Verifica a condição CFL (Courant-Friedrichs-Lewy) para estabilidade numérica.
        CFL = u * dt / dx <= 1.0 (para esquemas explícitos).
        
        Args:
            dt: Passo de tempo em segundos.
            u_max: Velocidade máxima esperada do vento (m/s).
            
        Returns:
            bool: True se estável, False se instável.
        """
        # O menor dx ocorre nos polos
        min_dx = np.min(self.dx)
        if min_dx < 1.0: min_dx = 1.0 # Evitar divisão ruim
        
        cfl_zonal = u_max * dt / min_dx
        cfl_meridional = u_max * dt / (self.raio * self.dlat)
        
        cfl_max = max(cfl_zonal, cfl_meridional)
        
        estavel = cfl_max <= 1.0
        
        if not estavel:
            print(f"[Grade] ALERTA DE ESTABILIDADE: CFL = {cfl_max:.2f} > 1.0")
            print(f"       Sugestão: Reduza dt ou aumente a resolução.")
        
        return estavel

    def resumo_detalhado(self) -> str:
        """Gera um relatório de texto detalhado sobre a geometria da grade."""
        relatorio = []
        relatorio.append("="*50)
        relatorio.append(" RELATÓRIO DE GEOMETRIA DA GRADE")
        relatorio.append("="*50)
        relatorio.append(f"Dimensões: {self.config.n_lat} (Lat) x {self.config.n_lon} (Lon) x {self.config.n_niv} (Nív)")
        relatorio.append(f"Tipo: {self.config.tipo_grade.capitalize()}")
        relatorio.append(f"Raio Planetário: {self.raio/1000:.2f} km")
        relatorio.append(f"Topo da Atmosfera: {self.config.altura_topo/1000:.2f} km")
        relatorio.append("-" * 30)
        relatorio.append(f"Resolução Latitudinal: {RAD_PARA_GRAUS*self.dlat:.4f} graus ({self.raio*self.dlat/1000:.2f} km)")
        relatorio.append(f"Resolução Longitudinal: {RAD_PARA_GRAUS*self.dlon:.4f} graus")
        relatorio.append(f"  -> dx Equador: {np.max(self.dx)/1000:.2f} km")
        relatorio.append(f"  -> dx Polar (75deg): {np.min(self.dx[abs(self.lat_graus)<75])/1000:.2f} km (aprox)")
        relatorio.append("-" * 30)
        relatorio.append(f"Total de Células Horizontais: {self.config.n_lat * self.config.n_lon}")
        relatorio.append(f"Total de Pontos 3D: {self.config.n_lat * self.config.n_lon * self.config.n_niv}")
        relatorio.append("="*50)
        return "\n".join(relatorio)

    def exportar_configuracao(self) -> Dict[str, Any]:
        """Exporta a configuração da grade como dicionário para serialização."""
        return {
            'n_lat': self.config.n_lat,
            'n_lon': self.config.n_lon,
            'n_niv': self.config.n_niv,
            'altura_topo': self.config.altura_topo,
            'tipo_grade': self.config.tipo_grade,
            'raio': self.raio
        }

    @staticmethod
    def lat_lon_para_indice(lat: float, lon: float, config: ConfigGrade) -> Tuple[int, int]:
        """
        Método estático auxiliar para encontrar o índice mais próximo de dada lat/lon.
        
        Args:
            lat: Latitude em graus (-90 a 90)
            lon: Longitude em graus (-180 a 180)
            config: Configuração da grade alvo
            
        Returns:
            (i_lat, i_lon) índices inteiros.
        """
        # Clamping
        lat = max(min(lat, 90.0), -90.0)
        
        # Normalização Lon (-180 a 180)
        while lon > 180.0: lon -= 360.0
        while lon < -180.0: lon += 360.0
        
        # Mapeamento linear simples (para grade regular)
        # Lat: -90 (index 0) ... +90 (index N-1)
        frac_lat = (lat + 90.0) / 180.0
        idx_lat = int(frac_lat * (config.n_lat - 1))
        
        # Lon: -180 (index 0) ... +180 (index N) circular
        frac_lon = (lon + 180.0) / 360.0
        idx_lon = int(frac_lon * config.n_lon) % config.n_lon
        
        return idx_lat, idx_lon

# Fim do módulo grade.py
