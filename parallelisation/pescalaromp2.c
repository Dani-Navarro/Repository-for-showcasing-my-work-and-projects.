#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main() {
    int n, p, i;
    float *x, *y, producto_escalar = 0.0;
    int *indice_inicio, *indice_fin;

    // Solicitar el tamaño de los vectores
    printf("Ingrese el tamaño de los vectores (n): ");
    scanf("%d", &n);

    // Validar el tamaño del vector
    if (n <= 0 || n > 1000000000) {
        printf("Error: el tamaño de los vectores debe estar en el rango 1 - 1.000.000.000.\n");
        return 1;
    }

    // Solicitar el número de procesos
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
    indice_inicio = malloc(p * sizeof(int));
    indice_fin = malloc(p * sizeof(int));

    if (x == NULL || y == NULL || indice_inicio == NULL || indice_fin == NULL) {
        printf("Error al asignar memoria.\n");
        free(x);
        free(y);
        free(indice_inicio);
        free(indice_fin);
        return 1;
    }

    // Calcular los índices de inicio y fin para cada proceso
    int base = n / p;  // Tamaño base
    int resto = n % p; // Elementos sobrantes

    for (i = 0; i < p; i++) {
        if (i == 0) {
            // Proceso 0 recibe el tamaño base + resto
            indice_inicio[i] = 0;
            indice_fin[i] = base - 1 + resto;
        } else {
            // Otros procesos
            indice_inicio[i] = i*base + resto;
            indice_fin[i] = (i+1)* base - 1 +  resto;
        }
    }

    // Verificar los índices calculados
    for (i = 0; i < p; i++) {
        printf("Proceso %d: indice_inicio = %d, indice_fin = %d\n", i, indice_inicio[i], indice_fin[i]);
    }

    // Región paralela para inicialización y cálculo del producto escalar
    #pragma omp parallel num_threads(p) reduction(+:producto_escalar) private(i)
    {
        int myrank = omp_get_thread_num(); // Identificador del hilo
        int inicio = indice_inicio[myrank];
        int fin = indice_fin[myrank];
        

        // Inicialización de las componentes asignadas
        for (i = inicio; i <= fin; i++) {
            x[i] = 1.0 / (i + 1);
            y[i] = i + 1;
        }
        

        // Cálculo del producto escalar parcial
        for (i = inicio; i <= fin; i++) {
            producto_escalar += x[i] * y[i];
        }
    }

    // El proceso maestro muestra el resultado
    printf("El producto escalar de los vectores es: %.6f\n", producto_escalar);

    // Liberar memoria
    free(x);
    free(y);
    free(indice_inicio);
    free(indice_fin);

    return 0;
}

