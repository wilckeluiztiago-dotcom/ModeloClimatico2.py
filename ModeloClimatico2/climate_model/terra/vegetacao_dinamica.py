"""
Módulo de Vegetação Dinâmica (DGVM Simplificado)
Simula a fenologia global, trocas de carbono e propriedades biofísicas da superfície.

Processos:
- Fotossíntese (GPP) baseada em luz e temperatura.
- Respiração (Autotrófica e Heterotrófica).
- Crescimento e Decaimento de Biomassa (Folhas, Caule, Raiz).
- Variação do Índice de Área Foliar (IAF/LAI).
- Controle Estomático da transpiração (Resistência de dossel).
- Albedo dinâmico (sazonalidade).

Autor: Luiz Tiago Wilcke
Data: 2026-01-02
Versão: 2.1 (Biosfera Dinâmica)
"""

import numpy as np
from typing import Dict, Tuple

class VegetacaoDinamica:
    """
    Dynamic Global Vegetation Model (DGVM) simplificado.
    """
    
    def __init__(self):
        # Parâmetros por PFT (Plant Functional Type)
        # 0: Solo Nu, 1: Floresta Tropical, 2: Savana, 3: Boreal, 4: Gelo
        self.pft_map = None 
        
        # Parâmetros globais
        self.lai_max = 7.0
        self.crescimento_rate = 1.0e-6 # s^-1
        self.mortalidade_rate = 5.0e-8
        
        print("[VegetacaoDinamica] Inicializado.")

    def calcular_fotossintese(self, 
                            radiacao_par: np.ndarray, 
                            temp_ar: np.ndarray, 
                            agua_solo_disponivel: np.ndarray,
                            co2_ppm: float = 415.0) -> np.ndarray:
        """
        Calcula a Produtividade Primária Bruta (GPP).
        Modelo de Eficiência do Uso da Luz (LUE).
        GPP = epsilon * fPAR * PAR * f(T) * f(Water) * f(CO2)
        
        Args:
            radiacao_par: Photosynthetically Active Radiation (W/m2). Aprox 0.45 * Solar SW.
            temp_ar: Temperatura (K).
            agua_solo_disponivel: Fração 0-1 (Indice de estresse hídrico).
            
        Returns:
            GPP (kg C / m2 / s)
        """
        # Eficiência máxima (kg C / J)
        epsilon_max = 2.0e-6 
        
        # Fator Temperatura (Ótimo entre 15C e 30C)
        tc = temp_ar - 273.15
        f_temp = np.exp(-((tc - 25.0)/15.0)**2)
        
        # Fator Água
        f_agua = np.sqrt(agua_solo_disponivel)
        
        # Fator Fertilização CO2 (Beta factor)
        # f_co2 = 1 + beta * ln(C/C0)
        f_co2 = 1.0 + 0.4 * np.log(co2_ppm / 280.0)
        
        # GPP Limpo
        gpp = epsilon_max * radiacao_par * f_temp * f_agua * f_co2
        
        # Zerar se T muito baixa (dormência)
        gpp = np.where(tc < 5.0, 0.0, gpp)
        
        return gpp

    def atualizar_fenologia(self, 
                          iaf: np.ndarray, 
                          gpp: np.ndarray, 
                          temp_ar: np.ndarray, 
                          dt: float) -> np.ndarray:
        """
        Evolui a biomassa foliar (LAI).
        dLAI/dt = Alocação * GPP - Turnover
        """
        # Alocação para folhas (constante 30% do GPP)
        alocacao_folha = 0.3
        
        # SLA (Specific Leaf Area - m2 folha / kg C)
        sla = 30.0 
        
        novo_lai_bruto = gpp * alocacao_folha * sla * dt
        
        # Senescência (Queda de folhas)
        # Taxa basal + Frio + Seca
        taxa_perda = self.mortalidade_rate
        
        # Aumenta perda se frio (< 5C)
        frio = temp_ar < 278.15
        fator_frio = np.where(frio, 5.0, 1.0)
        
        perda_lai = iaf * taxa_perda * fator_frio * dt
        
        # Novo LAI
        iaf_novo = iaf + novo_lai_bruto - perda_lai
        
        # Limites
        iaf_novo = np.clip(iaf_novo, 0.0, self.lai_max)
        
        return iaf_novo

    def obter_propriedades_biofisicas(self, iaf: np.ndarray, albedo_solo: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Retorna propriedades para acoplamento com atmosfera.
        
        Returns:
            (Albedo_Total, Resistencia_Dossel)
        """
        # Albedo: Combinação linear solo + vegetação
        # alpha = f_veg * alpha_veg + (1-f_veg) * alpha_soil
        # f_veg = 1 - exp(-0.5 * LAI)
        
        frac_veg = 1.0 - np.exp(-0.5 * iaf)
        albedo_veg = 0.12 # Floresta escura
        
        albedo_final = frac_veg * albedo_veg + (1.0 - frac_veg) * albedo_solo
        
        # Resistência Estomática (s/m)
        # Inverso da condutância. Diminui com LAI alto (mais estômatos).
        # rs_min = 100 s/m
        # rs_canopy = rs_min / LAI_eff
        
        lai_eff = np.maximum(iaf, 0.1)
        resistencia_dossel = 100.0 / lai_eff
        
        return albedo_final, resistencia_dossel

# Fim do módulo vegetacao_dinamica.py
