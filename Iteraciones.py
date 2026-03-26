"""Aplicación de consola para calcular raíces con el Método de Bisección.
Usa de forma fija la función f(x) = x^4 + 3x^3 - 2 y ejecuta automáticamente
el método con parámetros predefinidos para mostrar la evolución.
"""

from __future__ import annotations

import math
import sys
from typing import Callable, List, Tuple

import matplotlib.pyplot as plt


def funcion_objetivo(x: float) -> float:
	"""Función fija del problema: f(x) = x^4 + 3x^3 - 2."""

	return x**4 + 3 * x**3 - 2


def biseccion(
	f: Callable[[float], float],
	a: float,
	b: float,
	tolerancia: float = 1e-6,
	max_iter: int = 100,
) -> Tuple[float, List[Tuple[int, float, float, float, float, float, float]]]:
	"""Ejecuta el método de bisección y devuelve raíz aproximada e historial."""

	fa = f(a)
	fb = f(b)

	if fa == 0:
		return a, [(0, a, b, a, fa, fb, 0.0)]
	if fb == 0:
		return b, [(0, a, b, b, fa, fb, 0.0)]

	if fa * fb > 0:
		raise ValueError(
			"El intervalo inicial no encierra una raíz: f(a) y f(b) tienen el mismo signo."
		)

	historial: List[Tuple[int, float, float, float, float, float, float]] = []
	c_anterior: float | None = None

	for i in range(1, max_iter + 1):
		c = (a + b) / 2.0
		fc = f(c)
		error = abs(c - c_anterior) if c_anterior is not None else float("nan")

		historial.append((i, a, b, c, fa, fb, fc if math.isfinite(fc) else float("nan")))

		if abs(fc) < tolerancia:
			return c, historial

		if c_anterior is not None and error < tolerancia:
			return c, historial

		if fa * fc < 0:
			b = c
			fb = fc
		else:
			a = c
			fa = fc

		c_anterior = c

	return c, historial


def imprimir_historial(historial: List[Tuple[int, float, float, float, float, float, float]]) -> None:
	"""Imprime tabla de iteraciones de forma legible."""

	print("\nIteraciones del Método de Bisección")
	print("-" * 109)
	print(
		f"{'i':>3} | {'a':>14} | {'b':>14} | {'c=(a+b)/2':>14} | {'f(a)':>14} | {'f(b)':>14} | {'f(c)':>14}"
	)
	print("-" * 109)

	for i, a, b, c, fa, fb, fc in historial:
		print(
			f"{i:>3} | {a:>14.10f} | {b:>14.10f} | {c:>14.10f} | {fa:>14.10f} | {fb:>14.10f} | {fc:>14.10f}"
		)

	print("-" * 109)


def detectar_intervalos_con_raiz(
	f: Callable[[float], float],
	x_min: float,
	x_max: float,
	subintervalos: int,
) -> List[Tuple[float, float]]:
	"""Busca subintervalos donde hay cambio de signo y posible raíz."""

	paso = (x_max - x_min) / subintervalos
	intervalos: List[Tuple[float, float]] = []

	for i in range(subintervalos):
		a = x_min + i * paso
		b = a + paso
		fa = f(a)
		fb = f(b)

		if fa == 0:
			intervalos.append((a, a))
		elif fb == 0:
			intervalos.append((b, b))
		elif fa * fb < 0:
			intervalos.append((a, b))

	# Elimina duplicados cercanos debidos a bordes compartidos.
	intervalos_unicos: List[Tuple[float, float]] = []
	for actual in intervalos:
		if not intervalos_unicos:
			intervalos_unicos.append(actual)
			continue
		anterior = intervalos_unicos[-1]
		if abs(actual[0] - anterior[0]) > 1e-12 or abs(actual[1] - anterior[1]) > 1e-12:
			intervalos_unicos.append(actual)

	return intervalos_unicos


def graficar_funcion(f: Callable[[float], float], x_min: float, x_max: float, puntos: int = 1000) -> None:
	"""Grafica f(x) y el eje y=0 en el rango indicado."""

	xs = [x_min + (x_max - x_min) * i / (puntos - 1) for i in range(puntos)]
	ys = [f(x) for x in xs]

	plt.figure(figsize=(10, 5))
	plt.plot(xs, ys, label="f(x) = x^4 + 3x^3 - 2", color="tab:blue")
	plt.axhline(0, color="black", linewidth=1)
	plt.axvline(0, color="gray", linewidth=1, linestyle="--")
	plt.title("Método de Bisección - Visualización de la función")
	plt.xlabel("x")
	plt.ylabel("f(x)")
	plt.grid(True, alpha=0.3)
	plt.legend()
	plt.tight_layout()
	plt.show()


def main() -> None:
	print("=== Aplicación: Método de Bisección para cálculo de raíces ===")
	print("Función fija: f(x) = x^4 + 3x^3 - 2")
	print("Se pedirá un rango para graficar y detectar posibles raíces.\n")

	try:
		x_min = float(input("Ingresa x_min del rango: "))
		x_max = float(input("Ingresa x_max del rango: "))
		subintervalos = 50

		if x_min >= x_max:
			raise ValueError("Debe cumplirse x_min < x_max.")

		tolerancia = 1e-6
		max_iter = 100

		if tolerancia <= 0:
			raise ValueError("La tolerancia debe ser mayor que 0.")
		if max_iter <= 0:
			raise ValueError("Las iteraciones máximas deben ser mayores que 0.")

		print(f"Rango ingresado: [{x_min}, {x_max}]")

		f = funcion_objetivo
		graficar_funcion(f, x_min, x_max)

		intervalos = detectar_intervalos_con_raiz(f, x_min, x_max, subintervalos)
		if not intervalos:
			print("No se detectaron cambios de signo en ese rango.")
			print("Prueba ampliando el rango o aumentando subintervalos.")
			return

		print("Intervalos detectados con posible raíz:")
		for idx, (a, b) in enumerate(intervalos, start=1):
			print(f"{idx}. [{a:.6f}, {b:.6f}]")

		raices_encontradas: List[float] = []

		for idx, (a, b) in enumerate(intervalos, start=1):
			if a == b:
				raiz = a
				historial = [(0, a, b, a, f(a), f(b), 0.0)]
			else:
				raiz, historial = biseccion(f, a, b, tolerancia, max_iter)

			# Evita reportar dos veces la misma raíz por redondeo numérico.
			if any(abs(raiz - r) < 1e-5 for r in raices_encontradas):
				continue

			raices_encontradas.append(raiz)
			print(f"\n=== Raíz #{len(raices_encontradas)} ===")
			print(f"Intervalo usado: [{a:.6f}, {b:.6f}]")
			imprimir_historial(historial)
			print(f"Raíz aproximada: x = {raiz:.10f}")
			print(f"f(x) = {f(raiz):.10f}")
			print(f"Iteraciones realizadas: {len(historial)}")

		print("\nResumen de raíces encontradas:")
		for idx, r in enumerate(raices_encontradas, start=1):
			print(f"{idx}. x = {r:.10f}, f(x) = {f(r):.10f}")

	except Exception as e:
		print(f"\nError: {e}")
		sys.exit(1)


if __name__ == "__main__":
	main()
