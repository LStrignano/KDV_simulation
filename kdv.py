import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def derivata1(f):
    """Prima derivata con condizioni periodiche."""
    return np.roll(f, -1) - np.roll(f, 1)


def derivata3(f):
    """Terza derivata con condizioni periodiche."""
    return -(
        np.roll(f, -2)
        - np.roll(f, 2)
        - 2 * (np.roll(f, -1) - np.roll(f, 1))
    )


def runge_kutta(y0, force, dt):
    k1 = force(y0)
    k2 = force(y0 + dt * k1 / 2)
    k3 = force(y0 + dt * k2 / 2)
    k4 = force(y0 + dt * k3)

    return y0 + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


class funzione:

    def __init__(self, l, xmax):

        self.l = l
        self.xmax = xmax
        self.dx = xmax / (l - 1)
        self.X = np.linspace(-xmax / 2, xmax / 2, l)

        dx = xmax / l
        N = 1

        self.f = N * (N + 1) / (np.cosh(self.X)) ** 2

        def func(i):
            return N * (N + 1) / (np.cosh(i * dx)) ** 2

        i = -2 * l
        while i < 3 * l:
            self.f[i % l] += func(i)
            i += 1

    def forza_generalizzata(self, y):

        df = derivata1(y)
        d3f = derivata3(y)

        return 6 * y * df - d3f

    def move(self, dt):

        self.f = runge_kutta(
            self.f,
            self.forza_generalizzata,
            dt
        )


def animazione(lista, xmax, dt, T):

    salti = 2
    npassi = int(T / (dt * salti))

    obj = lista[0]

    fig, ax = plt.subplots(figsize=(9, 5))

    line, = ax.plot(obj.X, obj.f, lw=2)

    ax.set_xlim(-xmax / 2, xmax / 2)
    ax.set_ylim(-xmax, xmax)
    ax.grid(True)

    def update(frame):

        for _ in range(salti):
            obj.move(dt)

        line.set_ydata(obj.f)

        return line,

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=npassi,
        interval=1000 * dt,
        blit=True,
        repeat=False
    )

    plt.tight_layout()
    plt.show()

    return ani


def main():

    xmax = 40
    l = 200

    dt = 0.001 * (xmax / (l - 1))
    T = 4

    func = funzione(l, xmax)

    animazione([func], xmax, dt, T)


if __name__ == "__main__":
    main()