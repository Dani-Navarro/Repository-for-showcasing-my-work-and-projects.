
# Práctica Tema 4: Análisis No Supervisado
# FUNDAMENTOS DEL APRENDIZAJE ESTADÍSTICO (MCMC)
# María José Nueda Roldán y José Vicente Pérez (dmat.ua.es)


# ==== 1. ANÁLISIS DE COMPONENTES PRINCIPALES ====

# Usaremos las funciones princomp() y prcomp() con los datos NOTAS y USArrests.


### Datos Notas.txt ###

NOTAS <- read.table("NOTAS.txt",header=TRUE)
NOTAS <- as.matrix(NOTAS)
head(NOTAS)
round(cor(NOTAS),3)

p = ncol(NOTAS)
n = nrow(NOTAS)

NOTASc = NOTAS - (matrix(1,n,1)%*%apply(NOTAS,2,mean))        # datos centrados
NOTASs = NOTASc%*%diag(1/(apply(NOTAS,2,sd)*sqrt((n-1)/n)))   # datos escalados

## scale(NOTAS)

V = (1/n)*t(NOTASs)%*%NOTASs             # V = cov(NOTAS)*(n-1)/n 
eigen(V)

S = cor(NOTAS)
eigen(S)
library(corrplot)
corrplot(S)
corrplot(S,method="number",type="upper")

acp1 = princomp(NOTAS,cor=TRUE)
names(acp1)
summary(acp1)

# • sdev:     Desviación estándar de las CP = SQRT de los valores propios.
# • loadings: Vectores propios unitarios.
# • scores:   Valores que toman los individuos para las CP.

print("Valores propios de S: ")
acp1$sdev^2



screeplot(acp1, type="lines",main="")

q = 2

print("Loadings: ")
acp1$loadings[,1:q]

print("Scores: ")
scoresq = acp1$scores[,1:q]
head(scoresq)

var(scoresq)*(n-1)/n

# Interpretación de las CP
# Correlación entre las variables originales y las CP

cor(NOTAS,scoresq)       # acp1$loadings[,1:q]%*%diag(acp1$sdev[1:q])

# Calidad de representación de las variables originales

apply(cor(NOTAS,scoresq)^2,1,sum)

# Calidad de representación de los individuos

num = apply(scoresq^2,1,sum)
denom = apply(NOTASs^2,1,sum)
ro = num/denom

which(ro<0.9)

# Gráfico biplot

biplot(acp1)      # Por defecto, scale = 1

biplot(acp1,scale=0) 


#  Alternativamente a la función princomp() se puede aplicar prcomp(). 
#  Entre princomp() y prcomp() podemos destacar dos diferencias principales:
#  • Las varianzas con pr.comp() se calculan usando n−1 
#    en lugar de n (como se hace en princomp).
#  • prcomp() es capaz de llevar a cabo los cálculos y ofrecer resultados 
#    para el caso n<p.

acp2 = prcomp(NOTAS)
names(acp2)
summary(acp2)
 
 
 
### datos USArrests ###
 
 
 
states <- row.names(USArrests)
states
names(USArrests)
apply(USArrests,2,mean)
apply(USArrests,2,sd)

pr.out <- prcomp(USArrests,scale=TRUE)
names(pr.out)

pr.out$center
pr.out$scale
pr.out$rotation     # loadings

# En general hay min{n-1,p} CP informativas
# en un conjunto de datos con n observaciones y p variables. 

dim(pr.out$x)       # scores
head(pr.out$x)
pr.out$sdev         # raíz de valores propios
summary(pr.out)


biplot(pr.out, scale = 0)
pr.out$rotation = -pr.out$rotation # si se prefieren los positivos
pr.out$x = -pr.out$x
biplot(pr.out, scale = 0)

# La varianza explicada por cada componente principal:
pr.var <- pr.out$sdev^2
pr.var
pve <- pr.var/sum(pr.var)
pve
cumsum(pve)

par(mfrow = c(1,2))
plot(pve, xlab = "Principal Component",
    ylab = "Proportion of Variance Explained", ylim = c(0, 1),
    type = "b")
plot(cumsum(pve), xlab = "Principal Component",
    ylab = "Cumulative Proportion of Variance Explained",
    ylim = c(0, 1), type = "b")



# ==== Missing Values and Matrix Completion ====


X <- data.matrix(scale(USArrests))

pcob <- prcomp(X)     # es lo mismo hecho anteriormente en "pr.out"
summary(pcob)

sX <- svd(X)
names(sX)

round(sX$v,3)
round(pcob$rotation,3)  # loadings

# La matriz v es equivalente a la matriz de loadings 

head(t(sX$d * t(sX$u)))
head(pcob$x)               # scores

# La matriz u es equivalente a la matriz de scores 'estandarizados'

sX$d
sqrt(eigen(X%*%t(X))$values[1:4])
sqrt(eigen(t(X)%*%X)$values[1:4])

# d contiene los valores singulares


# Generamos 20 missings | Omitimos 20 valores
# de manera aleatoria en la matriz original 

nomit <- 20
set.seed(15)
ina <- sample(seq(50),nomit)
inb <- sample(1:4,nomit,replace = TRUE)
Xna <- X
index.na <- cbind(ina, inb)
Xna[index.na] <- NA

# Función necesaria para aplicar Algoritmo 12.1
# Iterative Algorithm for Matrix Completion (ISLR)

fit.svd <- function(X, M = 1) {
   svdob <- svd(X)
   svdob$u[, 1:M, drop = FALSE] %*%
     (svdob$d[1:M] * t(svdob$v[, 1:M, drop = FALSE]))
   }

# Step 1

Xhat <- Xna
xbar <- colMeans(Xna, na.rm = TRUE)
Xhat[index.na] <- xbar[inb]

# Step 2. 

thresh <- 1e-7
rel_err <- 1
iter <- 0
ismiss <- is.na(Xna)

mssold <- mean((scale(Xna, xbar, FALSE)[!ismiss])^2)
# MSE of the non-NA elements of the old version of Xhat

mss0 <- mean(Xna[!ismiss]^2)  
# mean of the squared non-missing elements


while(rel_err > thresh) {
    iter <- iter + 1

    # Step 2(a)

    Xapp <- fit.svd(Xhat, M = 1)

    # Step 2(b)

    Xhat[ismiss] <- Xapp[ismiss]

    # Step 2(c)

    mss <- mean(((Xna - Xapp)[!ismiss])^2)
    rel_err <- (mssold - mss) / mss0
    mssold <- mss
    cat("Iter:", iter, "MSS:", mss, "Rel. Err:", rel_err, "\n")
    }

# Se puede comprobar que la correlación entre reales y estimados con:

cor(Xapp[ismiss], X[ismiss])




# ==== 2. ANÁLISIS CLUSTER ====


# En esta práctica usaremos hclust(), kmeans() con los datos USArrests


### datos Pottery del paquete HSAUR


library(HSAUR)
?pottery
head(pottery)
dim(pottery)
D = dist(pottery)
library("lattice")
levelplot(as.matrix(D),xlab="Pot number",ylab="Pot number",cex=0.2)


h1 = hclust(D,method="single")
h2 = hclust(D,method="average")
h3 = hclust(D,method="complete")

plot(h2)
plot(h2, hang=-1, main="Average linkage",sub="",xlab="")
rect.hclust(h2, k=3, border="red")
abline(h=3, col="blue")

par(mfrow=c(3,1))
plot(h1, hang=-1, main="Single linkage",sub="",xlab="")
rect.hclust(h1, k=3, border="red")
plot(h2, hang=-1, main="Average linkage",sub="",xlab="")
rect.hclust(h2, k=3, border="red")
plot(h3, hang=-1, main="Complete linkage",sub="",xlab="")
rect.hclust(h3, k=3, border="red")


Single = cutree(h1,3)
Average = cutree(h2,3)
Complete = cutree(h3,3)

names(which(Complete==1))
names(which(Complete==2))
names(which(Complete==3))

# Comparaciones:

table(Average,Single)
table(Average,Complete)
table(Single,Complete)


### Utilizando D = 1-correlación


data = pottery
dcorrel <- matrix(rep(1, nrow(data)^2),nrow(data),nrow(data)
                 ) - cor(t(data),  use = "pairwise.complete.obs")

hc <- hclust(as.dist(dcorrel), method = "average")

plot(hc,hang=-1)

Dcorrel.ave = cutree(hc,3)

table(Dcorrel.ave,Average)



# ==== K-means Clustering ====


summary(pottery) 
# Quizás sería conveniente escalar datos antes de aplicar los métodos.
Xs = scale(pottery)

km.out = kmeans(Xs, 3)
names(km.out)
km.out$cluster
table(Single, km.out$cluster)

# Gráfico con SCW para diferentes soluciones:

wss = rep(0,10)
n=nrow(pottery)
wss[1] = (n-1)*sum(apply(pottery,2,var))
for(i in 2:10){
  wss[i] = sum(kmeans(pottery,i,nstart=10)$withinss)
}

plot(1:10, wss, type="b", xlab="Number of groups", ylab="Within groups sum of squares")



### Ejemplo simulado


set.seed(2)
sd = 0.5

SIMU = matrix(rnorm(60*2,sd=sd), ncol=2)
SIMU[1:20,] = SIMU[1:20,]+3
SIMU[21:40,1] = SIMU[21:40,1]+3
SIMU[41,2] = SIMU[41,2]+2

colnames(SIMU) = c("X1", "X2")
plot(SIMU, col = 4, pch=19)

D=dist(SIMU)
h1 = hclust(D,method="single")
h2 = hclust(D,method="complete")
h3 = hclust(D,method="average")
cut1=cutree(h1,3)
cut2=cutree(h2,3)
cut3=cutree(h3,3)

par(mfrow=c(1,3))
plot(SIMU, col = cut1, pch=19, main="Single")
plot(SIMU, col = cut2, pch=19,main="Average")
plot(SIMU, col = cut3, pch=19,main="Complete")

par(mfrow=c(1,1))
km = kmeans(SIMU,3,nstart=30) 
# repite el proceso nstart veces y escoge la mejor
plot(SIMU, col = km$cluster, pch=rep(c(7,8,19), each=20))



### Ejemplo simulado (ISLR)


set.seed(2)
x <- matrix(rnorm(50 * 2), ncol = 2)
x[1:25, 1] <- x[1:25, 1] + 3
x[1:25, 2] <- x[1:25, 2] - 4

km.out <- kmeans(x, 2, nstart = 20)

km.out$cluster

plot(x, col = (km.out$cluster + 1),
        main = "K-Means Clustering Results with K = 2",
        xlab = "", ylab = "", pch = 20, cex = 2)

set.seed(4)
km.out <- kmeans(x, 3, nstart = 20)
km.out

plot(x, col = (km.out$cluster + 1),
        main = "K-Means Clustering Results with K = 3",
        xlab = "", ylab = "", pch = 20, cex = 2)

# Sobre la opción nstart: 

set.seed(4)
km.out <- kmeans(x, 3, nstart = 1)
km.out$tot.withinss
km.out <- kmeans(x, 3, nstart = 20)
km.out$tot.withinss

