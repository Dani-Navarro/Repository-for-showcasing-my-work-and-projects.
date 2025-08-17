#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int n, rank, numprocs, i;
    double *x = NULL, *y = NULL, local_sum = 0.0, global_sum = 0.0;
    int inicio, fin;

    // Inicialización de MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numprocs);

    // Comprobación de que el número de procesos no supera el límite
    if (rank == 0){
        if (numprocs > 8){
        printf("Error: el número de procesos ha superado el límite de la máquina.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    if (rank == 0) {
        // Solicitar el tamaño de los vectores
        printf("Ingrese el tamaño de los vectores (n): \n");
        scanf("%d", &n);

        // Validar el tamaño del vector
        if (n <= 0 || n > 1000000000) {
            printf("Error: el tamaño de los vectores debe estar en el rango 1 - 1.000.000.000.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // Asignación dinámica de memoria
        x = malloc(n * sizeof(double));
        y = malloc(n * sizeof(double));

        if (x == NULL || y == NULL) {
            printf("Error al asignar memoria.\n");
            free(x);
            free(y);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // Inicialización de los vectores
        for (i = 0; i < n; i++) {
            x[i] = 1.0 / (i + 1);
            y[i] = i + 1;
        }
    }

    // Transmitir `n` a todos los procesos
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Asignar memoria dinámica en todos los procesos para los vectores
    if (rank != 0) {
        x = malloc(n * sizeof(double));
        y = malloc(n * sizeof(double));

        if (x == NULL || y == NULL) {
            printf("Error al asignar memoria en proceso %d.\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // Transmitir los vectores `x` e `y` a todos los procesos
    MPI_Bcast(x, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(y, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Calcular los índices de inicio y fin para cada proceso
    int base = n / numprocs;
    int resto = n % numprocs;

    if (rank < resto) {
        inicio = rank * (base + 1);
        fin = inicio + base;
    } else {
        inicio = rank * base + resto;
        fin = inicio + base - 1;
    }

    // Cálculo del producto escalar parcial
    for (i = inicio; i <= fin; i++) {
        local_sum += x[i] * y[i];
    }

    // Reducir los resultados parciales
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    // Mostrar el resultado en el proceso 0
    if (rank == 0) {
        printf("El producto escalar es: %f\n", global_sum);
    }

    // Liberar memoria
    free(x);
    free(y);

    // Finalizar MPI
    MPI_Finalize();
    return 0;
}
