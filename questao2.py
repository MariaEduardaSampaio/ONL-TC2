"""
TC2 - ELE077 Otimização Não Linear
Questão 2: Despacho econômico com perdas de transmissão (3 geradores).

Métodos: Penalidade Exterior e Lagrangeano Aumentado, da biblioteca otimo.py
da disciplina. O subproblema irrestrito de cada iteração é resolvido pelo
Simplex de Nelder-Mead (também da otimo.py).
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from otimo import PenalidadeExterior, LagrangeanoAumentado, NelderMeadSimplex

# ----------------------------------------------------------------------------
# Problema
# ----------------------------------------------------------------------------
DEMANDA = 850.0                                  # MW
A = np.array([0.15, 0.10, 0.25])                 # C_i = A_i P_i^2 + B_i P_i + C_i
B = np.array([38.0, 46.0, 40.0])
C = np.array([756.0, 451.0, 1049.0])
PMIN = np.array([150.0, 100.0, 50.0])            # (2c)-(2e)
PMAX = np.array([600.0, 400.0, 200.0])
BPERDAS = np.array([[0.000049, 0.000014, 0.000015],   # eq. (4)
                    [0.000014, 0.000045, 0.000016],
                    [0.000015, 0.000016, 0.000039]])
X0 = (PMIN + PMAX)/2  # ponto inicial: centro dos limites (375, 250, 125)


def custo(p):
    """Custo total de geração em R$/h, eq. (2a)."""
    p = np.asarray(p)
    return np.sum(A*p**2 + B*p + C)


def perdas(p):
    """Perdas de transmissão PL em MW, eq. (3)."""
    p = np.asarray(p)
    return p @ BPERDAS @ p


def h(p):
    """Balanço de potência, eq. (2b), na forma h(p) = 0."""
    return np.sum(p) - DEMANDA - perdas(p)


restricoes = [h]
tipos = ['=']
for i in range(3):  # limites na forma g(p) <= 0
    restricoes += [lambda p, i=i: PMIN[i] - p[i], lambda p, i=i: p[i] - PMAX[i]]
    tipos += ['<', '<']


def violacao(p):
    """Maior violação entre todas as restrições (0 se factível)."""
    return max([abs(h(p))] + [max(0., g(p)) for g in restricoes[1:]])


# ----------------------------------------------------------------------------
# Configuração dos métodos
# ----------------------------------------------------------------------------
PRECISAO = 1e-5      # critério de parada do método restrito (MW)
MAXAVAL = 100000


def irrestrito():
    return NelderMeadSimplex(precisao=1e-8)


metodos = {
    'Penalidade Exterior': (
        PenalidadeExterior(precisao=PRECISAO, maxaval=MAXAVAL),
        dict(penalidade=1.0, aceleracao=1.5)),
    'Lagrangeano Aumentado': (
        LagrangeanoAumentado(precisao=PRECISAO, maxaval=MAXAVAL),
        dict(penalidade=1.0, aceleracao=1.2)),
}

# ----------------------------------------------------------------------------
# Execução
# ----------------------------------------------------------------------------
solucoes = {}
print(f"{'Método':24s} {'P1':>9s} {'P2':>9s} {'P3':>9s} {'PL':>8s} "
      f"{'custo':>12s} {'|h(P)|':>9s} {'iter':>5s} {'aval':>6s}")
for nome, (metodo, parametros) in metodos.items():
    s = metodo.resolva(custo, X0, restricoes, tipos, irrestrito(),
                       **parametros)
    s.xhist = s.xhist.reshape(len(s.xhist), -1)
    solucoes[nome] = s
    p = s.x
    print(f"{nome:24s} {p[0]:9.4f} {p[1]:9.4f} {p[2]:9.4f} "
          f"{perdas(p):8.4f} {custo(p):12.4f} {abs(h(p)):9.2e} "
          f"{len(s.xhist)-1:5d} {s.aval:6d}")

# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
pasta = Path(__file__).parent / 'relatorio' / 'figuras'
pasta.mkdir(parents=True, exist_ok=True)
estilos = {'Penalidade Exterior': dict(marker='s', color='C1', mfc='none', ms=7),
           'Lagrangeano Aumentado': dict(marker='^', color='C2', ms=4)}

fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
for nome, s in solucoes.items():
    k = np.arange(len(s.xhist))
    eixos[0].plot(k, [custo(p) for p in s.xhist], **estilos[nome],
                  label=nome)
    eixos[1].semilogy(k, [violacao(p) for p in s.xhist], **estilos[nome],
                      label=nome)
eixos[0].set_ylabel(r'Custo $f(\mathbf{P}_k)$ (R\$/h)')
eixos[1].set_ylabel(r'Violação máxima das restrições (MW)')
for ax in eixos:
    ax.set_xlabel('Iteração $k$')
    ax.grid(alpha=0.3)
eixos[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(pasta / 'q2_convergencia.pdf')
plt.close(fig)

print(f"\nFiguras salvas em {pasta}")
