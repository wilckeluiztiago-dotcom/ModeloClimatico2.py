"""
Módulo de Gerenciamento de Estado
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Dict
from .grade import Grade

class GerenciadorEstado:
    def __init__(self, grade: Grade):
        self.grade = grade
        self.variaveis: Dict[str, np.ndarray] = {}
        self.metadados: Dict[str, dict] = {}

    def alocar_variavel(self, nome: str, tipo_forma: str, unidades: str, descricao: str, 
                        valor_inicial: float = 0.0):
        """
        Aloca memória para uma nova variável.
        tipo_forma: '3d' (niv, lat, lon), '2d' (lat, lon), '1d_lat', '1d_niv'
        """
        if nome in self.variaveis:
            # print(f"Aviso: Variável {nome} já existe.")
            return

        forma = None
        if tipo_forma == '3d':
            forma = (self.grade.config.n_niv, self.grade.config.n_lat, self.grade.config.n_lon)
        elif tipo_forma == '2d':
            forma = (self.grade.config.n_lat, self.grade.config.n_lon)
        elif tipo_forma == '1d_lat':
            forma = (self.grade.config.n_lat,)
        elif tipo_forma == '1d_niv':
            forma = (self.grade.config.n_niv,)
        else:
            raise ValueError(f"Tipo de forma desconhecido: {tipo_forma}")

        self.variaveis[nome] = np.full(forma, valor_inicial, dtype=np.float64)
        self.metadados[nome] = {
            'unidades': unidades,
            'descricao': descricao,
            'tipo_forma': tipo_forma
        }

    def obter(self, nome: str) -> np.ndarray:
        if nome not in self.variaveis:
            raise KeyError(f"Variável {nome} não encontrada.")
        return self.variaveis[nome]

    def definir(self, nome: str, valor: np.ndarray):
        if nome not in self.variaveis:
            raise KeyError(f"Variável {nome} não encontrada.")
        if valor.shape != self.variaveis[nome].shape:
            raise ValueError(f"Formato incompatível para {nome}.")
        self.variaveis[nome] = valor

    def atualizar(self, nome: str, valor: np.ndarray):
        self.definir(nome, valor)

    def obter_estatisticas(self, nome: str):
        val = self.variaveis[nome]
        return {
            'min': np.min(val),
            'max': np.max(val),
            'media': np.mean(val),
            'desvio': np.std(val)
        }

    def listar_variaveis(self):
        return list(self.variaveis.keys())
