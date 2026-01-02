"""
Módulo de Configuração de Tempo e Calendário
Autor: Luiz Tiago Wilcke
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

@dataclass
class ConfigTempo:
    data_inicio: datetime
    data_fim: datetime
    delta_t: float  # Segundos
    tempo_atual: datetime = None
    passos_executados: int = 0

    def __post_init__(self):
        if self.tempo_atual is None:
            self.tempo_atual = self.data_inicio

class GerenciadorTempo:
    def __init__(self, config: ConfigTempo):
        self.config = config

    def avancar(self):
        """Avança a simulação em um passo de tempo."""
        self.config.tempo_atual += timedelta(seconds=self.config.delta_t)
        self.config.passos_executados += 1

    def obter_progresso(self) -> float:
        total_segundos = (self.config.data_fim - self.config.data_inicio).total_seconds()
        segundos_decorridos = (self.config.tempo_atual - self.config.data_inicio).total_seconds()
        if total_segundos == 0:
            return 1.0
        return min(max(segundos_decorridos / total_segundos, 0.0), 1.0)
    
    def obter_fator_sazonal(self):
        dia_do_ano = self.config.tempo_atual.timetuple().tm_yday
        import math
        return 0.5 + 0.5 * math.cos(2 * math.pi * (dia_do_ano - 172) / 365.25)

    def terminou(self) -> bool:
        return self.config.tempo_atual >= self.config.data_fim
