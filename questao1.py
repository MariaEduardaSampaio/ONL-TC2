"""
TC2 - ELE077 Otimização Não Linear
Questão 1: Treliça de três barras (P = 20).

Métodos: Penalidade Interior, Penalidade Exterior e Lagrangeano Aumentado,
todos da biblioteca otimo.py da disciplina. O subproblema irrestrito de cada
iteração é resolvido pelo Simplex de Nelder-Mead (também da otimo.py).
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from otimo import (PenalidadeInterior, PenalidadeExterior,
                   LagrangeanoAumentado, NelderMeadSimplex)

# ----------------------------------------------------------------------------
# Problema
# ----------------------------------------------------------------------------
P = 20.0
S2 = np.sqrt(2)
X0 = [1.0, 3.0]  # ponto inicial sugerido (factível)


def f(x):
    """Peso da treliça, eq. (1a)."""
    return 2*S2*x[0] + x[1]


def den(x):
    return S2*x[0]**2 + 2*x[0]*x[1]


# Todas as restrições escritas na forma g(x) <= 0
restricoes = [
    lambda x: P*(x[1] + S2*x[0])/den(x) - 20,  # (1b) estresse máx. barra 1
    lambda x: P/(x[0] + S2*x[1]) - 20,         # (1c) estresse máx. barra 2
    lambda x: -P*x[1]/den(x) + 5,              # (1d) estresse mín. barra 3
    lambda x: 0.1 - x[0],                      # (1e) limites de x1
    lambda x: x[0] - 5,
    lambda x: 0.1 - x[1],                      # (1e) limites de x2
    lambda x: x[1] - 5,
]
tipos = ['<'] * len(restricoes)


def gmax(x):
    """Maior valor de g_i(x): > 0 indica violação."""
    return max(g(x) for g in restricoes)


def f_barreira(x):
    """Objetivo usado na Penalidade Interior: vale +inf fora da região
    factível, para que o Nelder-Mead não aceite pontos além da barreira."""
    return np.inf if gmax(x) >= 0 else f(x)


# ----------------------------------------------------------------------------
# Configuração dos métodos
# ----------------------------------------------------------------------------
PRECISAO = 1e-5      # critério de parada do método restrito
MAXAVAL = 100000


def irrestrito():
    return NelderMeadSimplex(precisao=1e-8)


metodos = {
    'Penalidade Interior': (
        PenalidadeInterior(precisao=PRECISAO, maxaval=MAXAVAL), f_barreira,
        dict(penalidade=1.0, desaceleracao=0.5)),
    'Penalidade Exterior': (
        PenalidadeExterior(precisao=PRECISAO, maxaval=MAXAVAL), f,
        dict(penalidade=1.0, aceleracao=1.5)),
    'Lagrangeano Aumentado': (
        LagrangeanoAumentado(precisao=PRECISAO, maxaval=MAXAVAL), f,
        dict(penalidade=1.0, aceleracao=1.2)),
}

# ----------------------------------------------------------------------------
# Execução
# ----------------------------------------------------------------------------
solucoes = {}
print(f"{'Método':24s} {'x1':>10s} {'x2':>10s} {'f(x)':>10s} "
      f"{'max g(x)':>10s} {'iter':>5s} {'aval':>6s}")
for nome, (metodo, objetivo, parametros) in metodos.items():
    s = metodo.resolva(objetivo, X0, restricoes, tipos, irrestrito(),
                       **parametros)
    s.xhist = s.xhist.reshape(len(s.xhist), -1)
    solucoes[nome] = s
    print(f"{nome:24s} {s.x[0]:10.6f} {s.x[1]:10.6f} {f(s.x):10.6f} "
          f"{gmax(s.x):10.2e} {len(s.xhist)-1:5d} {s.aval:6d}")

# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
pasta = Path(__file__).parent / 'relatorio' / 'figuras'
pasta.mkdir(parents=True, exist_ok=True)
estilos = {'Penalidade Interior': dict(marker='o', color='C0', ms=4),
           'Penalidade Exterior': dict(marker='s', color='C1', mfc='none', ms=7),
           'Lagrangeano Aumentado': dict(marker='^', color='C2', ms=4)}

# Região factível, curvas de nível e trajetórias
x1, x2 = np.meshgrid(np.linspace(0.1, 1.6, 400), np.linspace(0.1, 3.2, 400))
X = [x1, x2]
factivel = np.all([g(X) <= 0 for g in restricoes], axis=0)

fig, eixos = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (xl, yl) in zip(eixos, [((0.1, 1.6), (0.1, 3.2)),
                                ((0.70, 0.90), (0.35, 0.65))]):
    ax.contourf(x1, x2, factivel, levels=[0.5, 1.5], colors=['0.85'])
    cs = ax.contour(x1, x2, f(X), levels=20, cmap='viridis', linewidths=0.6)
    for g in restricoes[:3]:  # fronteiras de (1b), (1c) e (1d)
        ax.contour(x1, x2, g(X), levels=[0], colors='k', linewidths=1)
    for nome, s in solucoes.items():
        ax.plot(s.xhist[:, 0], s.xhist[:, 1], **estilos[nome],
                label=nome)
    ax.set_xlim(xl)
    ax.set_ylim(yl)
    ax.set_xlabel(r'$x_1$')
    ax.set_ylabel(r'$x_2$')
    ax.grid(alpha=0.3)
eixos[0].clabel(cs, fontsize=7)
for ax, rotulos in zip(eixos, [[('(1b)', 0.45, 2.2), ('(1c)', 0.15, 0.68),
                                ('(1d)', 1.47, 2.3)],
                               [('(1b)', 0.715, 0.60), ('(1d)', 0.87, 0.455)]]):
    for texto, xt, yt in rotulos:
        ax.text(xt, yt, texto, fontsize=9)
eixos[0].set_title('Região factível (cinza) e trajetórias')
eixos[1].set_title('Detalhe próximo ao ótimo')
eixos[0].legend(loc='upper left', fontsize=8)
fig.tight_layout()
fig.savefig(pasta / 'q1_trajetorias.pdf')
plt.close(fig)

# Convergência: f(x_k) e max g_i(x_k) por iteração
fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
for nome, s in solucoes.items():
    k = np.arange(len(s.xhist))
    eixos[0].plot(k, [f(x) for x in s.xhist], **estilos[nome],
                  label=nome)
    eixos[1].plot(k, [gmax(x) for x in s.xhist], **estilos[nome],
                  label=nome)
eixos[0].set_ylabel(r'$f(\mathbf{x}_k)$')
eixos[1].set_ylabel(r'$\max_i\, g_i(\mathbf{x}_k)$')
eixos[1].set_yscale('symlog', linthresh=1e-6)
eixos[1].axhline(0, color='k', lw=0.8)
for ax in eixos:
    ax.set_xlabel('Iteração $k$')
    ax.grid(alpha=0.3)
eixos[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(pasta / 'q1_convergencia.pdf')
plt.close(fig)

print(f"\nFiguras salvas em {pasta}")
