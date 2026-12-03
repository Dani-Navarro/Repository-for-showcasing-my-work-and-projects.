
# Práctica Tema 4: Análisis No Supervisado
# FUNDAMENTOS DEL APRENDIZAJE ESTADÍSTICO (MCMC)
# María José Nueda Roldán y José Vicente Pérez (dmat.ua.es)


# ==== 3. ESCALAS MULTIDIMENSIONALES ====


####  EJEMPLO 1  ####

# El fichero disicoches.txt contiene las comparaciones 2 a 2 realizadas por un individuo sobre de 12 coches y
# caracoches.txt la información sobre las características de los coches evaluados: tamaño (cm), potencia(CV),
# consumo(l/100km) y precio(euros).

D = read.table("disicoches.txt")
D = as.dist(D)
carac = read.table("caracoches.txt",header=TRUE,row.names=1)

# Análisis Métrico 

emd.1 = cmdscale(D, eig=TRUE, x.ret=TRUE)
names(emd.1)

Sigma = -0.5*emd.1$x
emd.1$eig                # autovalores de Sigma
eigen(Sigma)$values

plot(emd.1$points, type = "n")
text(emd.1$points, labels = c(1:12))
cumsum(emd.1$eig^2 / sum(emd.1$eig^2))
dist(emd.1$points)

Y = emd.1$points%*%t(emd.1$points)

cumsum(emd.1$eig^2 / sum(emd.1$eig^2))[2]
1-(norm(Y-Sigma,type="E")^2/norm(Sigma,type="E")^2)

norm((as.matrix(dist(emd.1$points))-as.matrix(D)),type="E")^2/norm(as.matrix(D),type="E")^2

# Calidad de representación

cumsum(emd.1$eig^2 / sum(emd.1$eig^2))[2]     # 0.9655698



# Análisis No Métrico
# Aplica un análisis no métrico y comprueba si mejora el ajuste obtenido con la solución clásica.


# El método no métrico parte de la configuración clásica y evalúa el ajuste mediante una medida denominada "stress".
# Si la solución obtenida tiene un nivel de stress que no alcanza el mínimo fijado,
# el método trata de encontrar una nueva configuración que será de nuevo evaluada. 
# El proceso acaba cuando ocurre una de las dos condiciones siguientes:
# 1. El nº de iteraciones supera un valor fijado (maxit).
# 2. La mejora del stress o diferencia de stress entre dos iteraciones no supera el nivel prefijado (tol).
  

library(MASS)
emd.2 = isoMDS(D)
plot(emd.2$points, type = "n")
text(emd.2$points, labels =c(1:12),col=2)
# sum((as.matrix(dist(emd.2$points))-as.matrix(D))^2)

she2 = Shepard(D,emd.2$points)
plot(she2)
cor(she2$x, she2$y)

names(she2) 

she2$x   # disimilaridades
sort(D)

sort(she2$y)   # distancias puntos emd.2
sort(dist(emd.2$points))

Y2 = emd.2$points%*%t(emd.2$points)
1-(norm(Y2-Sigma,type="E")^2/norm(Sigma,type="E")^2)

# Representa en 2 dimensiones los 12 coches. 
# ¿Qué coche se diferencia más con respecto al primer eje?
# ¿Y respecto al segundo?
  
# El coche que se diferencia más con respecto al 1er eje es el 11.
# El coche que se diferencia más con respecto al 2º eje es el 12.


# Interpreta los ejes obtenidos a partir de la matriz de correlaciones de la 
# configuración obtenida con la información caracoches

cor(carac,emd.1$points)



####  EJEMPLO 2  ####



# A partir de las distancias por carretera de algunas ciudades europeas disponibles en el conjunto de datos
# eurodist, obtén una representación en dos dimensiones de las ciudades aplicando EMD métrico.

eurodist

emd.1 = cmdscale(eurodist, eig=TRUE, x.ret=TRUE)
Sigma = -0.5*emd.1$x
plot(emd.1$points, type = "n")
text(emd.1$points, labels =  attributes(eurodist)$Labels)
cumsum(emd.1$eig^2 / sum(emd.1$eig^2))
dist(emd.1$points)

Y = emd.1$points%*%t(emd.1$points)

cumsum(emd.1$eig^2 / sum(emd.1$eig^2))[2]
1-(norm(Y-Sigma,type="E")^2/norm(Sigma,type="E")^2)

# Indica una medida de la bondad del ajuste obtenido.

cumsum(emd.1$eig^2 / sum(emd.1$eig^2))[2]  

# 0.977388

# Interpreta los ejes obtenidos a partir del gráfico.

# 1er eje: Longitud W(-) E(+)
#  2º eje: Latitud S(+) N(-)




#### Variables cualitativas


# Cuando las variables son cualitativas podremos calcular una medida de disimilaridad a partir de las variables
# binarias que se definen a partir de cada categoría. Al aplicar la función dist() se escogerá el método binary.

# En el siguiente ejemplo aplicamos el análisis para representar en 2 ejes a 7 animales con respecto a algunas
# de sus características:

animals = read.csv("animals.csv", sep=";", row.names = 1)
dis = dist(animals, method = "binary")
emd.1 = cmdscale(dis, eig=TRUE)
plot(emd.1$points, type = "n")
text(emd.1$points, labels = rownames(animals))





# ==== 4. ANÁLISIS DE CORRESPONDENCIAS ====



####  EJEMPLO  ####


DATA = read.table("DATA.txt",header=TRUE)
head(DATA)
T1 = table(DATA)
T1
summary(T1)

dim(T1)
df = (dim(T1)[1]-1)*(dim(T1)[2]-1)
qchisq(0.95,df)
1-pchisq(22.661,df)


# Formato xtabs: 
T2 = xtabs(data = DATA)  
T2
summary(T2)


# Datos en tabla de contingencia:

TABLA = read.table("TABLA.txt")
class(TABLA)
summary(TABLA)
T3 = as.table(as.matrix(TABLA))
T3
summary(T3) 



## Función corresp()

library(MASS)
?corresp
out = corresp(TABLA,nf=2)
out
names(out)
biplot(out)

valuesc = (out$cor)^2
YIc = out$rscore*matrix(out$cor,5,2,byrow=TRUE)
YJc = out$cscore*matrix(out$cor,4,2,byrow=TRUE)



