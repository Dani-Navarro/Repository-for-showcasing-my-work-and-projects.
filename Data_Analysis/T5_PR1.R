
# Práctica Tema 5: Métodos de Clasificación
# FUNDAMENTOS DEL APRENDIZAJE ESTADÍSTICO (MCMC)
# María José Nueda Roldán y José Vicente Pérez (dmat.ua.es)


# ==== 1. ANÁLISIS DISCRIMINANTE ====


# EJEMPLO 1: Heart.csv 

data1 = read.csv("Heart.csv",row.names = 1)
data1 = na.omit(data1) #Eliminamos 6 individuos con missings
dim(data1)

top_Data = head(data1)
top_Data

par(mfrow=c(2,3))
 boxplot(data1$Age~data1$AHD)
 boxplot(data1$RestBP~data1$AHD)
 boxplot(data1$Chol~data1$AHD)
 boxplot(data1$MaxHR~data1$AHD)
 boxplot(data1$Oldpeak~data1$AHD)
 barplot(table(data1$Sex,data1$AHD),beside=TRUE,col=gray.colors(2),ylim=c(0,150))
 legend("topleft",c("Mujer","Hombre"),fill=gray.colors(2))

 
library(MASS)
lda1 = lda(AHD ~., data1)
pred1 = predict(lda1, data1)
names(pred1)

t1 = table(pred1$class, data1$AHD) #matriz de confusión
t1

(sum(t1)-sum(diag(t1)))/sum(t1) #proporción de errores

head(pred1$posterior)

plot(lda1)

n = nrow(data1)
set.seed(1)       #necesario para reproducir resultados
train = sample(n,250)
data.test = data1[-train,]
lda1 = lda(AHD ~., data1, subset = train)
pred1 = predict(lda1, data.test)
t1 = table(pred1$class, data.test$AHD) #matriz de confusión
t1

(sum(t1)-sum(diag(t1)))/sum(t1) #proporción de errores


# EJEMPLO 2: Iris

head(iris)
dim(iris)

plot(iris[,-5], col=as.numeric(iris$Species),pch=20)

lda2 = lda(Species~Sepal.Length+Sepal.Width+Petal.Length+Petal.Width, iris)
pred2 = predict(lda2, iris)
names(pred2)
table(pred2$class, iris$Species)

par(mfrow=c(1,1))
plot(pred2$x, col=as.numeric(iris$Species),pch=20)
legend("bottomright",c("Setosa","Versicolor","Virginica"),col=c(1,2,3),pch=20)


# EJEMPLO 3: Khan

library(ISLR)
names(Khan)

dim(Khan$xtrain)
dim(Khan$xtest)
length(Khan$ytrain)
length(Khan$ytest)

table(Khan$ytrain)
table(Khan$ytest)

data30 = as.data.frame(Khan$xtrain)
lda30 = lda(Khan$ytrain~.,data30)
           
data31 = as.data.frame(Khan$xtrain[,1:30])
lda31 = lda(Khan$ytrain~., data31)
pred3 = predict(lda31, data31)

plot(lda31, col=as.numeric(Khan$ytrain),cex=1)

t3 = table(pred3$class, Khan$ytrain)
t3

(sum(t3)-sum(diag(t3)))/sum(t3)

xtest = as.data.frame(Khan$xtest[,1:30])
pred.test3 = predict(lda31, xtest)
t3.test = table(pred.test3$class, Khan$ytest)
t3.test

(sum(t3.test)-sum(diag(t3.test)))/sum(t3.test)


