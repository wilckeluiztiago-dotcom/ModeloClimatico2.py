# Modelo Climático Avançado da Terra
### Autor: Luiz Tiago Wilcke
### Versão: 2.0 (High Complexity Edition)

## Visão Geral
Este projeto implementa um Modelo de Circulação Geral (GCM) completo e modular para simulação do sistema climático terrestre. Desenvolvido em Python com foco em física avançada, rigor matemático e arquitetura de software extensível, o modelo integra a dinâmica da atmosfera, oceanos, biosfera e criosfera.

## Arquitetura do Sistema
O modelo é composto por mais de 30 módulos especializados divididos em domínios físicos:

### 1. Núcleo (`core/`)
- **Grade Esférica (`grade.py`)**: Geometria 3D latitude-longitude-sigma com métricas de curvatura exatas.
- **Solvers Numéricos (`solver_edp.py`, `solver_edo.py`)**: Operadores diferenciais de 4ª ordem e integradores temporais Runge-Kutta.
- **Gerenciador de Estado**: Sistema centralizado de variáveis prognósticas.

### 2. Atmosfera (`atmosfera/`)
- **Dinâmica**: Equações Primitivas de Navier-Stokes (Momento, Continuidade, Hidrostática).
- **Radiação**: Esquema espectral "Two-Stream" para Onda Curta (UV/Vis/NIR) e Onda Longa (IR) com efeito estufa e nuvens.
- **Microfísica**: Esquema de 5 espécies (Vapor, Nuvem Liq, Nuvem Gelo, Chuva, Neve).
- **Termodinâmica**: Conservação de energia estática seca e úmida.

### 3. Oceano (`oceano/`)
- **Dinâmica**: Circulação impulsionada pelo vento (Ekman) e Sverdrup.
- **Termodinâmica**: Camada Mista (Mixed Layer) com penetração solar e convecção.
- **Acoplamento**: Fluxos turbulentos Bulk (Large & Pond) para calor e momentum.

### 4. Superfície e Criosfera (`terra/`, `criosfera/`)
- **Topografia**: Geração procedural fractal de continentes e relevo.
- **Vegetação**: Modelo dinâmico (DGVM) com fotossíntese e fenologia.
- **Solo**: Termodinâmica de múltiplas camadas.
- **Neve**: Acumulação, envelhecimento de albedo e derretimento.

## Principais Equações
O núcleo do modelo resolve o seguinte sistema de equações parciais diferenciais:

$$ \frac{\partial \mathbf{V}}{\partial t} = -(\mathbf{V} \cdot \nabla) \mathbf{V} - f \mathbf{k} \times \mathbf{V} - \nabla \Phi + \mathbf{F} $$
$$ \frac{\partial \theta}{\partial t} = -\mathbf{V} \cdot \nabla \theta + Q_{diabatico} $$
$$ \frac{\partial p_s}{\partial t} = -\int_0^1 \nabla \cdot (p_s \mathbf{V}) d\sigma $$

Onde $\mathbf{V}$ é o vetor vento, $\theta$ a temperatura potencial, $p_s$ a pressão superficial e $\Phi$ o geopotencial.

## Como Executar

### Pré-requisitos
- Python 3.8+
- NumPy

### Instalação
O projeto não requer instalação complexa além das dependências padrão.
```bash
git clone https://github.com/luiztiagowilcke/modelo-climatico.git
cd modelo-climatico
pip install numpy
```

### Rodando a Simulação
Para iniciar uma integração padrão:
```bash
python3 main.py
```
Isso iniciará o loop temporal, exibindo diagnósticos globais (U_max, Temp Média) no terminal em tempo real.

## Resultados e Saída
O modelo gera logs numéricos de alta precisão (4+ dígitos significativos) monitorando a conservação de massa e energia.
A resolução padrão (configurável em `main.py`) é adequada para capturar ondas de Rossby e células de Hadley.

---
**Direitos Autorais © 2026 Luiz Tiago Wilcke**
Desenvolvido com foco em simulação científica de alta fidelidade.
