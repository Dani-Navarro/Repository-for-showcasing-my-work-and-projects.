#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main() {
    int n, p, i, n_proces;
    float *x, *y, producto_escalar = 0.0;

    // Proceso maestro solicita el tamaño de los vectores
    printf("Ingrese el tamaño de los vectores (n): ");
    scanf("%d", &n);

    // Validar el tamaño del vector
    if (n <= 0 || n > 1000000000) {
        printf("Error: el tamaño de los vectores debe estar en el rango 1 - 1.000.000.000.\n");
        return 1;
    }

    // Proceso maestro solicita el número de procesos
    printf("Ingrese el número de procesos (p): ");
    scanf("%d", &p);

    // Validar el número de procesos
    if (p <= 0 || p > 8) {
        printf("Error: el número de procesos debe estar en el rango 1 - 8.\n");
        return 1;
    }

    // Asignación dinámica de memoria
    x = malloc(n * sizeof(float));
    y = malloc(n * sizeof(float));

    if (x == NULL || y == NULL) {
        printf("Error al asignar memoria.\n");
        free(x);
        free(y);
        return 1;
    }

    // Inicialización de los vectores
    for (i = 0; i < n; i++) {
        x[i] = 1.0 / (i + 1);
        y[i] = i + 1;
    }

    // Cálculo del producto escalar en paralelo con reducción
    #pragma omp parallel num_threads(p) reduction(+:producto_escalar)
    {
        #pragma omp for
        for (i = 0; i < n; i++) {
            producto_escalar += x[i] * y[i];
        }
    }

    // El proceso maestro muestra el resultado
    printf("El producto escalar de los vectores es: %.6f\n", producto_escalar);

    // Liberar memoria
    free(x);
    free(y);

    return 0;
}
