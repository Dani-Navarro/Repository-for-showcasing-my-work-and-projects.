#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int n, rank, numprocs, i;
    double *x = NULL, *y = NULL, local_sum = 0.0, global_sum = 0.0;
    double *local_x, *local_y;
    int *sendcounts, *displs;

    // Inicialización de MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numprocs);

    // Comprobación de que el número de procesos no supera el límite
    if (rank == 0) {
        if (numprocs > 8) {
            printf("Error: el número de procesos ha superado el límite de la máquina.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    if (rank == 0) {
        // Solicitar el tamaño de los vectores
        printf("Ingrese el tamaño de los vectores (n): \n");
        scanf("%d", &n);

        // Validar el tamaño del vector
        if (n <= 0 || n > 100000000) {
            printf("Error: el tamaño de los vectores debe estar en el rango 1 - 1.000.000.000.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // Difundir el tamaño del vector a todos los procesos
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Asignación dinámica de memoria para vectores en el proceso 0
    if (rank == 0) {
        x = (double*)malloc(n * sizeof(double));
        y = (double*)malloc(n * sizeof(double));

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

    // Calcular los tamaños y desplazamientos para Scatterv
    sendcounts = (int*)malloc(numprocs * sizeof(int));
    displs = (int*)malloc(numprocs * sizeof(int));

    int base = n / numprocs;
    int resto = n % numprocs;

    for (i = 1; i < numprocs; i++) {
        sendcounts[i] = base;// Cantidad a elementos a mandar
        displs[i] = i*base + resto;//Posición comienzo
    }

    sendcounts[0] = base + resto;
    displs[0] = 0;

    // Asignación de memoria para los subvectores locales
    local_x = (double*)malloc(sendcounts[rank] * sizeof(double));
    local_y = (double*)malloc(sendcounts[rank] * sizeof(double));

    if (local_x == NULL || local_y == NULL) {
        printf("Error al asignar memoria local.\n");
        free(local_x);
        free(local_y);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Distribuir los datos de los vectores x e y usando MPI_Scatterv
    MPI_Scatterv(x, sendcounts, displs, MPI_DOUBLE, local_x, sendcounts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(y, sendcounts, displs, MPI_DOUBLE, local_y, sendcounts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Mostrar cuántos elementos maneja cada proceso
    printf("Proceso %d maneja %d elementos.\n", rank, sendcounts[rank]);

    // Cálculo del producto escalar parcial
    for (i = 0; i < sendcounts[rank]; i++) {
        local_sum += local_x[i] * local_y[i];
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
    free(local_x);
    free(local_y);
    free(sendcounts);
    free(displs);

    // Finalizar MPI
    MPI_Finalize();
    return 0;
}
