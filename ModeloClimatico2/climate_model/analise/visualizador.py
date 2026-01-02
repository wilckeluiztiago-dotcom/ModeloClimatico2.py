"""
Módulo de Visualização e Análise (Pós-processamento)
Gera gráficos 2D (mapas) e séries temporais de alta qualidade para o modelo climático.

Funcionalidades:
- Mapas de contorno (Contour plots) para variáveis atmosféricas e oceânicas.
- Gráficos de séries temporais para diagnósticos globais.
- Formatação científica rigorosa (LaTeX style se disponível, precisão numérica).
- Paletas de cores perceptualmente uniformes (Viridis, Plasma, Cividis).

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
Versão: 2.1 (Visualização Científica)
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Dict, List

class PlotadorClimatico:
    """Gerador de visualizações para o modelo GCM."""
    
    def __init__(self, diretorio_saida: str = "resultados"):
        self.output_dir = diretorio_saida
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            
        # Configuração de estilo
        plt.style.use('bmh') # Estilo limpo
        self.dpi = 150
        
        print(f"[Visualizador] Inicializado. Saída em: {self.output_dir}")

    def plotar_campo_2d(self, 
                      campo: np.ndarray, 
                      lats: np.ndarray, 
                      lons: np.ndarray, 
                      nome_var: str, 
                      unidade: str, 
                      tempo_str: str,
                      nivel_idx: int = None):
        """
        Gera um mapa global (Lat x Lon) de uma variável.
        """
        # Tratar dimensões (se for 3D, pega um nível)
        if campo.ndim == 3:
            if nivel_idx is None:
                nivel_idx = 0 # Superfície/Fundo por padrão (Index 0 ou -1 depende da var)
            dados = campo[nivel_idx, :, :]
            titulo_nivel = f" (Nível {nivel_idx})"
        else:
            dados = campo
            titulo_nivel = ""

        # Converter radianos para graus se necessário
        lat_deg = np.rad2deg(lats) if np.max(np.abs(lats)) < 7.0 else lats
        lon_deg = np.rad2deg(lons) if np.max(np.abs(lons)) < 7.0 else lons
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Mapa de cores
        cmap = 'viridis'
        if 'Temperatura' in nome_var or 'theta' in nome_var:
            cmap = 'RdBu_r' # Divergente para anomalias ou termico
        elif 'Precipitacao' in nome_var or 'Umidade' in nome_var:
            cmap = 'Blues'
        
        # Contourf
        # Nota: lons e lats devem ser 2D meshgrid para contourf idealmente, 
        # ou 1D se grade regular. Assumindo meshgrid ou arrays compatíveis.
        
        cf = ax.contourf(lon_deg, lat_deg, dados, levels=20, cmap=cmap, extend='both')
        cbar = plt.colorbar(cf, ax=ax, label=f"{nome_var} [{unidade}]")
        
        # Decoracao
        ax.set_title(f"{nome_var}{titulo_nivel} - {tempo_str}")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(True, alpha=0.3)
        
        # Salvar
        nome_arquivo = f"{self.output_dir}/{nome_var.lower().replace(' ', '_')}_{tempo_str.replace(':', '-')}.png"
        plt.savefig(nome_arquivo, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        
        print(f"[Plot] Salvo: {nome_arquivo}")

    def plotar_diagnosticos_globais(self, 
                                  historico: Dict[str, List[float]], 
                                  tempos: List[float]):
        """
        Plota evolução temporal de médias globais.
        """
        fig, axs = plt.subplots(len(historico), 1, figsize=(10, 3*len(historico)), sharex=True)
        
        if len(historico) == 1:
            axs = [axs]
            
        for ax, (chave, valores) in zip(axs, historico.items()):
            ax.plot(tempos, valores, 'k-', linewidth=1.5)
            ax.set_ylabel(chave)
            ax.grid(True)
            
            # Estatísticas na legenda
            media = np.mean(valores)
            desvio = np.std(valores)
            ax.set_title(f"{chave} (Média: {media:.6f}, Std: {desvio:.6f})", fontsize=10)
            
        axs[-1].set_xlabel("Tempo de Simulação (s)")
        plt.tight_layout()
        
        plt.savefig(f"{self.output_dir}/diagnosticos_globais.png", dpi=self.dpi)
        plt.close(fig)

# Fim do módulo visualizador.py
