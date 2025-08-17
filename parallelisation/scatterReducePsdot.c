#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int n, rank, numprocs, i;
    double *x = NULL, *y = NULL, local_sum = 0.0, global_sum = 0.0;
    double *local_x, *local_y;
    int local_n, resto, start_index, end_index;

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

    // Calcular el tamaño de los datos locales y el resto
    local_n = n / numprocs;
    resto = n % numprocs;

    // Calcular índices iniciales y finales para cada proceso
    if (rank == 0) {
        start_index = 0;
        end_index = resto + local_n - 1;
    } else {
        start_index = resto + rank * local_n;
        end_index = start_index + local_n - 1;
    }

    printf("Proceso %d: rango de índices [%d, %d]\n", rank, start_index, end_index);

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

    // Asignación de memoria para los subvectores locales
    local_x = (double*)malloc(local_n * sizeof(double));
    local_y = (double*)malloc(local_n * sizeof(double));

    if (local_x == NULL || local_y == NULL) {
        printf("Error al asignar memoria local.\n");
        free(local_x);
        free(local_y);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Ajustar el buffer de envío para MPI_Scatter
    double *scatter_buffer_x = NULL;
    double *scatter_buffer_y = NULL;

    if (rank == 0) {
        scatter_buffer_x = x + resto; // Comenzar desde el índice "resto"
        scatter_buffer_y = y + resto;
    }

    // Distribuir los datos de los vectores x e y usando MPI_Scatter
    if (rank == 0) {
        MPI_Scatter(scatter_buffer_x, local_n, MPI_DOUBLE, MPI_IN_PLACE, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatter(scatter_buffer_y, local_n, MPI_DOUBLE, MPI_IN_PLACE, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    } else {
        MPI_Scatter(scatter_buffer_x, local_n, MPI_DOUBLE, local_x, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatter(scatter_buffer_y, local_n, MPI_DOUBLE, local_y, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    // El proceso raíz maneja su propio fragmento inicial
    if (rank == 0) {
        for (i = 0; i < resto; i++) {
            local_sum += x[i] * y[i];
        }
        for (i = 0; i < local_n; i++) {
            local_sum += x[resto + i] * y[resto + i];
        }
    } else {
        // Cálculo del producto escalar parcial para los datos locales
        for (i = 0; i < local_n; i++) {
            local_sum += local_x[i] * local_y[i];
        }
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

    // Finalizar MPI
    MPI_Finalize();
    return 0;
}
