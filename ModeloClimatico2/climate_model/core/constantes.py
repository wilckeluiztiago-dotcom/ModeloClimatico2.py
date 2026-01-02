"""
Módulo de Constantes Físicas e Planetárias
Este módulo define constantes fundamentais e parâmetros específicos da Terra
usados em todo o modelo climático.
Autor: Luiz Tiago Wilcke
"""

# Constantes Fundamentais (SI units)
CONSTANTE_BOLTZMANN = 1.380649e-23  # J/K
CONSTANTE_PLANCK = 6.62607015e-34   # J s
CONSTANTE_GRAVITACIONAL_UNIVERSAL = 6.67430e-11 # m^3 kg^-1 s^-2
CONSTANTE_GAS_UNIVERSAL = 8.314462618 # J/(mol K)
NUMERO_AVOGADRO = 6.02214076e23     # mol^-1
VELOCIDADE_LUZ = 299792458          # m/s
CONSTANTE_STEFAN_BOLTZMANN = 5.670374419e-8 # W m^-2 K^-4

# Parâmetros da Terra
RAIO_TERRA = 6371000.0              # m (Raio médio)
GRAVIDADE_TERRA = 9.80665           # m/s^2 (Aceleração padrão)
VELOCIDADE_ANGULAR_TERRA = 7.2921e-5 # rad/s
AREA_SUPERFICIE_TERRA = 4 * 3.141592653589793 * RAIO_TERRA**2 # m^2
MASSA_ATMOSFERA = 5.1480e18         # kg

# Propriedades da Água e Ar
DENSIDADE_AR_NIVEL_MAR = 1.225      # kg/m^3
CALOR_ESPECIFICO_AR_PRESSAO_CONST = 1005.0 # J/(kg K)
CALOR_ESPECIFICO_AR_VOLUME_CONST = 718.0   # J/(kg K)
CONSTANTE_GAS_AR_SECO = 287.058     # J/(kg K)
CONSTANTE_GAS_VAPOR_AGUA = 461.5     # J/(kg K)
CALOR_LATENTE_VAPORIZACAO = 2.501e6 # J/kg (a 0C)
CALOR_LATENTE_FUSAO = 3.34e5        # J/kg
DENSIDADE_AGUA_DO_MAR = 1025.0      # kg/m^3
CALOR_ESPECIFICO_AGUA_MAR = 3993.0  # J/(kg K)

# Constantes Solares
CONSTANTE_SOLAR = 1361.0            # W/m^2 (Irradiância solar total)
ALBEDO_MEDIO_TERRA = 0.30           # Adimensional

# Composicão Atmosférica (Frações molares aproximadas)
N2_FRACAO = 0.7808
O2_FRACAO = 0.2095
AR_FRACAO = 0.0093
CO2_FRACAO_REF = 415.0e-6           # ppmv (Referência)

# Conversões
KELVIN_PARA_CELSIUS = -273.15
PRESSAO_PADRAO = 101325.0           # Pa

def get_coriolis_param(latitude_rad):
    """Calcula o parâmetro de Coriolis f = 2 * Omega * sin(lat)."""
    import math
    return 2 * VELOCIDADE_ANGULAR_TERRA * math.sin(latitude_rad)

def get_gravidade_latitude(latitude_rad):
    """Retorna a gravidade corrigida pela latitude (fórmula de Somigliana simplificada)."""
    import math
    sin2 = math.sin(latitude_rad)**2
    return 9.780327 * (1 + 0.0053024 * sin2 - 0.0000058 * sin2**2)
