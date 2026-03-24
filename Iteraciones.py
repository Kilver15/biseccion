"""Aplicación de consola para calcular raíces con el Método de Bisección.
Usa de forma fija la función f(x) = x^4 + 3x^3 - 2 y ejecuta automáticamente
el método con parámetros predefinidos para mostrar la evolución.
"""

from __future__ import annotations

import math
from typing import Callable, List, Tuple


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
	print("-" * 95)
	print(
		f"{'i':>3} | {'a':>12} | {'b':>12} | {'c=(a+b)/2':>12} | {'f(a)':>12} | {'f(b)':>12} | {'f(c)':>12}"
	)
	print("-" * 95)

	for i, a, b, c, fa, fb, fc in historial:
		print(
			f"{i:>3} | {a:>12.6f} | {b:>12.6f} | {c:>12.6f} | {fa:>12.6e} | {fb:>12.6e} | {fc:>12.6e}"
		)

	print("-" * 95)


def main() -> None:
	print("=== Aplicación: Método de Bisección para cálculo de raíces ===")
	print("Función fija: f(x) = x^4 + 3x^3 - 2\n")

	try:
		# Parámetros fijos de ejecución (sin pedir datos al usuario)
		a = 0.0
		b = 1.0
		tolerancia = 1e-6
		max_iter = 100

		if tolerancia <= 0:
			raise ValueError("La tolerancia debe ser mayor que 0.")
		if max_iter <= 0:
			raise ValueError("Las iteraciones máximas deben ser mayores que 0.")
		if a >= b:
			raise ValueError("Debe cumplirse a < b.")

		print(f"Intervalo fijo: [a, b] = [{a}, {b}]")
		print(f"Tolerancia fija: {tolerancia}")
		print(f"Iteraciones máximas fijas: {max_iter}\n")

		f = funcion_objetivo
		raiz, historial = biseccion(f, a, b, tolerancia, max_iter)

		imprimir_historial(historial)
		print(f"\nRaíz aproximada: x = {raiz:.10f}")
		print(f"f(x) = {f(raiz):.10e}")
		print(f"Iteraciones realizadas: {len(historial)}")

	except Exception as e:
		print(f"\nError: {e}")


if __name__ == "__main__":
	main()
