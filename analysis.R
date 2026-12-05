
# install.packages(c("dplyr","ggplot2","e1071","nnet","rpart","rpart.plot","class","neuralnet","caret","corrplot","cluster","factoextra","Hmisc"))

library(dplyr)
library(ggplot2)
library(e1071)       
library(nnet)        
library(rpart)       
library(rpart.plot)  
library(class)       
library(neuralnet)   
library(caret)       
library(corrplot)   
library(cluster)   
library(factoextra) 
library(Hmisc)

# 1. DESCRIEREA DATELOR + SURSA + STATISTICI DESCRIPTIVE

date <- read.csv("UCI_Credit_Card.csv", header = TRUE)
set.seed(123)
date <- date[sample(nrow(date), 3000), ]
date <- date %>% select(-ID)
date$EDUCATION[date$EDUCATION %in% c(0, 5, 6)] <- 4
date <- date %>% rename(default = default.payment.next.month)
write.csv(date, "date_3000", row.names = FALSE)

numerice_tmp <- date[, c("LIMIT_BAL", "AGE", "PAY_0", "BILL_AMT1", "BILL_AMT2", "PAY_AMT1", "PAY_AMT2")]
distante <- mahalanobis(numerice_tmp, colMeans(numerice_tmp), cov(numerice_tmp))
prag <- qchisq(0.9999, df = ncol(numerice_tmp))
outlieri_idx <- which(distante > prag)
cat("Numar outlieri eliminati:", length(outlieri_idx), "\n")
date <- date[-outlieri_idx, ]
cat("Observatii ramase dupa eliminare outlieri:", nrow(date), "\n")

cat("=== DIMENSIUNEA SETULUI DE DATE ===\n")
cat("Numar observatii:", nrow(date), "\n")
cat("Numar atribute:  ", ncol(date), "\n\n")
cat("=== PRIMELE 6 RANDURI ===\n")
print(head(date))
cat("\n=== STRUCTURA ===\n")
str(date)
cat("\n=== STATISTICI DESCRIPTIVE (variabile numerice) ===\n")
numerice <- date %>% select(LIMIT_BAL, AGE, PAY_0, BILL_AMT1, BILL_AMT2,
                            PAY_AMT1, PAY_AMT2)
print(summary(numerice))

cat("\n=== DISTRIBUTIA VARIABILELOR CATEGORIALE ===\n")
cat("SEX:\n"); print(table(date$SEX))
cat("\nEDUCATION:\n"); print(table(date$EDUCATION))
cat("\nDEFAULT:\n"); print(table(date$default))

cat("\n=== VALORI LIPSA ===\n")
print(colSums(is.na(date)))
date$SEX <- factor(date$SEX, levels = c(1, 2), labels = c("Male", "Female"))
date$EDUCATION <- factor(date$EDUCATION, levels = c(1, 2, 3, 4), labels = c("Graduate", "University", "High_School", "Others"))
date$default <- factor(date$default, levels = c(0, 1), labels = c("No_Default", "Default"))

ggplot(date, aes(x = LIMIT_BAL, fill = default)) +
  geom_histogram(bins = 20, alpha = 0.7, position = "identity") +
  scale_fill_manual(values = c("steelblue", "tomato")) +
  labs(title = "Distributia limitei de credit pe clase default",
       x = "Limita credit (NT$)", y = "Frecventa") +
  theme_minimal()

ggplot(date, aes(x = default, y = AGE, fill = default)) +
  geom_boxplot(alpha = 0.7) +
  scale_fill_manual(values = c("steelblue", "tomato")) +
  labs(title = "Distributia varstei pe clase default",
       x = "Default", y = "Varsta") +
  theme_minimal()

ggplot(date, aes(x = EDUCATION, fill = default)) +
  geom_bar(position = "fill", alpha = 0.85) +
  scale_fill_manual(values = c("steelblue", "tomato")) +
  labs(title = "Proportia default-ului pe nivel de educatie",
       x = "Educatie", y = "Proportie") +
  theme_minimal()

cor_rezultat <- rcorr(as.matrix(numerice))
corrplot(cor_rezultat$r,
         method = "color",
         type = "upper",
         addCoef.col = "black",
         number.cex = 0.7,
         tl.cex = 0.8,
         tl.col = "black",
         title = "Matricea de corelatie",
         mar = c(0,0,1,0))

# 2. CLUSTERIZARE FUZZY (Fuzzy C-Means)

cat("\n\n=== CAPITOL 2: CLUSTERIZARE FUZZY ===\n")

date_fcm <- scale(numerice)

withinerrors <- c()
set.seed(123)
for (k in 2:6) {
  fcm_tmp <- e1071::cmeans(date_fcm, centers = k, iter.max = 100, m = 2)
  withinerrors <- c(withinerrors, fcm_tmp$withinerror)
}
elbow_df <- data.frame(k = 2:6, withinerror = withinerrors)
cat("Withinerror pentru k=2..6:\n")
print(elbow_df)
ggplot(elbow_df, aes(x = k, y = withinerror)) +
  geom_line(color = "steelblue", linewidth = 1.2) +
  geom_point(color = "tomato", size = 3) +
  scale_x_continuous(breaks = 2:6) +
  labs(title = "Elbow Method - alegerea numarului de clustere",
       x = "Numar clustere (k)", y = "Withinerror") +
  theme_minimal()

cat("\nScor Silhouette pentru diferite k:\n")
sil_scores <- c()
for (k in 2:4) {
  fcm_tmp <- e1071::cmeans(date_fcm, centers = k, iter.max = 100, m = 2)
  sil_tmp <- silhouette(fcm_tmp$cluster, dist(date_fcm))
  scor <- round(mean(sil_tmp[, 3]), 4)
  sil_scores <- c(sil_scores, scor)
  cat("k =", k, "| Silhouette mediu:", scor, "\n")
}

# k optim este 2 (cea mai mare valoare) 
k_optim_fcm <- 2

date_fcm <- scale(numerice)
fcm_final <- e1071::cmeans(date_fcm, centers = k_optim_fcm, iter.max = 100, m = 2)
cluster_crisp <- fcm_final$cluster
fviz_cluster(list(data = date_fcm, cluster = cluster_crisp),
             geom = "point",
             ellipse.type = "norm",
             palette = "Set2",
             ggtheme = theme_minimal(),
             main = paste("Clustere Fuzzy C-Means (k=", k_optim_fcm, ") - PCA"))

cat("\nCentroizii clusterelor (k=", k_optim_fcm, "):\n")
print(fcm_final$centers)

cat("\nMatricea de apartenenta - primele 10 observatii:\n")
print(round(fcm_final$membership[1:10, ], 4))

cluster_crisp <- fcm_final$cluster
date$cluster_fcm <- factor(cluster_crisp)

cat("\nDistributia observatiilor pe clustere:\n")
print(table(date$cluster_fcm))

cat("\nCross-tabelare cluster vs default:\n")
print(table(Cluster = date$cluster_fcm, Default = date$default))

sil_final <- silhouette(cluster_crisp, dist(date_fcm))
cat("\nScor mediu Silhouette (k=", k_optim_fcm, "):", round(mean(sil_final[, 3]), 4), "\n")
fviz_silhouette(sil_final, palette = "Set2", ggtheme = theme_minimal())

# 3. REGRESIE LOGISTICA BINOMIALA SI MULTINOMIALA

cat("\n\n=== CAPITOL 3: REGRESIE LOGISTICA ===\n")
set.seed(123)
idx_train <- createDataPartition(date$default, p = 0.7, list = FALSE)
train <- date[idx_train, ]
test  <- date[-idx_train, ]
cat("Set antrenare:", nrow(train), "observatii\n")
cat("Set testare: ", nrow(test),  "observatii\n")

cat("\n--- 3A. Regresie logistica binomiala ---\n")

train$default_num <- ifelse(train$default == "Default", 1, 0)
test$default_num  <- ifelse(test$default  == "Default", 1, 0)
model_bin <- glm(default_num ~ LIMIT_BAL + AGE + PAY_0 +
                   BILL_AMT1 + PAY_AMT1 + SEX + EDUCATION,
                 data = train,
                 family = binomial(link = "logit"))
cat("\nRezumat model binomial:\n")
print(summary(model_bin))

cat("\nOdds Ratios (exp(coef)):\n")
print(exp(coef(model_bin)))
prob_bin <- predict(model_bin, newdata = test, type = "response")
pred_bin <- ifelse(prob_bin > 0.5, "Default", "No_Default")
pred_bin <- factor(pred_bin, levels = levels(test$default))

cat("\nMatrice de confuzie (Regresie logistica binomiala):\n")
cm_bin <- confusionMatrix(pred_bin, test$default, positive = "Default")
print(cm_bin)

cat("\n--- 3B. Regresie logistica multinomiala ---\n")
train$EDUCATION <- relevel(train$EDUCATION, ref = "Graduate")
model_multi <- multinom(EDUCATION ~ LIMIT_BAL + AGE + PAY_0 +
                          BILL_AMT1 + PAY_AMT1 + default_num,
                        data = train,
                        MaxNWts = 5000,
                        trace = FALSE)
cat("\nRezumat model multinomial:\n")
print(summary(model_multi))

z_scores <- summary(model_multi)$coefficients /
  summary(model_multi)$standard.errors
p_values  <- 2 * (1 - pnorm(abs(z_scores)))
cat("\np-values:\n")
print(round(p_values, 4))

pred_multi <- predict(model_multi, newdata = test)
cat("\nMatrice de confuzie (Regresie logistica multinomiala):\n")
print(table(Prezis = pred_multi, Real = test$EDUCATION))
acc_multi <- mean(pred_multi == test$EDUCATION)
cat("Acuratete model multinomial:", round(acc_multi, 4), "\n")

# 4. ARBORI DE REGRESIE SI DE CLASIFICARE + CURATARE

cat("\n\n=== CAPITOL 4: ARBORI DECIZIONALI ===\n")
cat("\n--- 4A. Arbore de clasificare (default) ---\n")
set.seed(123)
arbore_cls <- rpart(default ~ LIMIT_BAL + AGE + PAY_0 +
                      BILL_AMT1 + BILL_AMT2 + PAY_AMT1 + PAY_AMT2 +
                      SEX + EDUCATION,
                    data  = train,
                    method = "class",
                    parms  = list(split = "gini"),
                    control = rpart.control(minsplit = 10,
                                            minbucket = 5,
                                            cp = 0.001))
cat("\nStructura arbore initial:\n")
print(arbore_cls)

rpart.plot(arbore_cls,
           type  = 4,
           extra = 104,
           main  = "Arbore de clasificare - initial")
cat("\nImportanta variabilelor:\n")
print(arbore_cls$variable.importance)

cat("\nTabelul CP (pentru curatarea arborelui):\n")
printcp(arbore_cls)
plotcp(arbore_cls)
cp_optim <- arbore_cls$cptable[
  which.min(arbore_cls$cptable[, "xerror"]), "CP"]
cat("\nCP optim:", cp_optim, "\n")
arbore_cls_curat <- prune(arbore_cls, cp = cp_optim)
cat("\nStructura arbore curat:\n")
print(arbore_cls_curat)

rpart.plot(arbore_cls_curat,
           type  = 4,
           extra = 104,
           main  = "Arbore de clasificare - CURAT (pruned)")

pred_cls <- predict(arbore_cls_curat, newdata = test, type = "class")
cat("\nMatrice de confuzie (Arbore clasificare curat):\n")
cm_cls <- confusionMatrix(pred_cls, test$default, positive = "Default")
print(cm_cls)

cat("\n--- 4B. Arbore de regresie (LIMIT_BAL) ---\n")
set.seed(123)
arbore_reg <- rpart(LIMIT_BAL ~ AGE + PAY_0 + BILL_AMT1 + BILL_AMT2 +
                      PAY_AMT1 + PAY_AMT2 + SEX + EDUCATION + default_num,
                    data   = train,
                    method = "anova",
                    control = rpart.control(minsplit = 10,
                                            minbucket = 5,
                                            cp = 0.001))

rpart.plot(arbore_reg,
           type = 4,
           main = "Arbore de regresie - initial")

printcp(arbore_reg)

cp_reg <- arbore_reg$cptable[
  which.min(arbore_reg$cptable[, "xerror"]), "CP"]

arbore_reg_curat <- prune(arbore_reg, cp = cp_reg)

rpart.plot(arbore_reg_curat,
           type = 4,
           main = "Arbore de regresie - CURAT")

pred_reg <- predict(arbore_reg_curat, newdata = test)
rmse <- sqrt(mean((pred_reg - test$LIMIT_BAL)^2))
cat("\nRMSE arbore regresie curat:", round(rmse, 2), "\n")

# 5. KNN DE CLASIFICARE

cat("\n\n=== CAPITOL 5: KNN ===\n")

normalize <- function(x) (x - min(x)) / (max(x) - min(x))

knn_vars <- c("LIMIT_BAL", "AGE", "PAY_0", "BILL_AMT1",
              "BILL_AMT2", "PAY_AMT1", "PAY_AMT2")

train_knn <- as.data.frame(lapply(train[, knn_vars], normalize))
test_knn  <- as.data.frame(lapply(test[, knn_vars], normalize))

train_knn$SEX_num <- ifelse(train$SEX == "Male", 1, 0)
test_knn$SEX_num  <- ifelse(test$SEX  == "Male", 1, 0)

train_knn$EDU_num <- as.numeric(train$EDUCATION)
test_knn$EDU_num  <- as.numeric(test$EDUCATION)

label_train <- train$default
label_test  <- test$default

rezultate_k <- data.frame(k = integer(), acuratete = numeric())
set.seed(123)
for (k_val in c(1, 3, 5, 7, 9, 11, 13, 15)) {
  pred_knn_tmp <- knn(train = train_knn,
                      test  = test_knn,
                      cl    = label_train,
                      k     = k_val)
  acc <- mean(pred_knn_tmp == label_test)
  rezultate_k <- rbind(rezultate_k,
                       data.frame(k = k_val, acuratete = acc))
}

cat("\nAcuratete KNN pentru diferite valori k:\n")
print(rezultate_k)

ggplot(rezultate_k, aes(x = k, y = acuratete)) +
  geom_line(color = "steelblue", linewidth = 1.2) +
  geom_point(color = "tomato", size = 3) +
  scale_x_continuous(breaks = rezultate_k$k) +
  labs(title = "KNN - Acuratete in functie de k",
       x = "k (numarul de vecini)", y = "Acuratete") +
  theme_minimal()

k_optim <- rezultate_k$k[which.max(rezultate_k$acuratete)]
cat("\nk optim:", k_optim, "\n")

pred_knn <- knn(train = train_knn,
                test  = test_knn,
                cl    = label_train,
                k     = k_optim)

cat("\nMatrice de confuzie (KNN, k=", k_optim, "):\n")
cm_knn <- confusionMatrix(pred_knn, label_test, positive = "Default")
print(cm_knn)

# 6. RETELE NEURONALE PENTRU CLASIFICARE

cat("\n\n=== CAPITOL 6: RETEA NEURONALA ===\n")
train_nn <- train_knn
test_nn  <- test_knn

train_nn$default_num <- ifelse(train$default == "Default", 1, 0)
test_nn$default_num  <- ifelse(test$default  == "Default", 1, 0)

vars_nn <- c("LIMIT_BAL", "AGE", "PAY_0", "BILL_AMT1",
             "BILL_AMT2", "PAY_AMT1", "PAY_AMT2",
             "SEX_num", "EDU_num")

formula_nn <- as.formula(
  paste("default_num ~", paste(vars_nn, collapse = " + "))
)

# Retea neuronala 1: 1 strat ascuns cu 5 neuroni
set.seed(123)
model_nn <- neuralnet(formula_nn,
                      data       = train_nn,
                      hidden     = c(5),        
                      linear.output = FALSE,   
                      threshold  = 0.01,
                      stepmax    = 1e6,
                      err.fct    = "ce",       
                      act.fct    = "logistic")
try(dev.off(), silent = TRUE)
plot(model_nn,
     information = TRUE,
     main        = "Arhitectura Reteaua Neuronala (hidden=5)")

prob_nn <- predict(model_nn, newdata = test_nn)
pred_nn <- factor(ifelse(prob_nn > 0.5, "Default", "No_Default"),
                  levels = c("No_Default", "Default"))

cat("\nMatrice de confuzie (Retea neuronala, hidden=5):\n")
cm_nn <- confusionMatrix(pred_nn, test$default, positive = "Default")
print(cm_nn)

#Retea neuronala 2: 1 strat ascuns cu 3 neuroni
set.seed(321)
model_nn2 <- neuralnet(formula_nn,
                       data       = train_nn,
                       hidden     = c(3),
                       linear.output = FALSE,
                       threshold  = 0.01,
                       stepmax    = 1e6,
                       err.fct    = "ce",
                       act.fct    = "logistic")
try(dev.off(), silent = TRUE)
plot(model_nn2, information = TRUE, main = "Arhitectura Reteaua Neuronala (hidden=3)")

prob_nn2 <- predict(model_nn2, newdata = test_nn)
pred_nn2 <- factor(ifelse(prob_nn2 > 0.5, "Default", "No_Default"),
                   levels = c("No_Default", "Default"))

cat("\nMatrice de confuzie (Retea neuronala, hidden=c(3)):\n")
cm_nn2 <- confusionMatrix(pred_nn2, test$default, positive = "Default")
print(cm_nn2)

# 7. COMPARATIE FINALA A MODELELOR DE CLASIFICARE

cat("\n\n=== COMPARATIE FINALA MODELE ===\n")
comparatie <- data.frame(
  Model = c("Reg. Logistica Binomiala",
            "Arbore Clasificare (Curat)",
            paste0("KNN (k=", k_optim, ")"),
            "Retea Neuronala (5 neuroni)",
            "Retea Neuronala (3 neuroni)"),
  Acuratete = c(
    round(cm_bin$overall["Accuracy"], 4),
    round(cm_cls$overall["Accuracy"], 4),
    round(cm_knn$overall["Accuracy"], 4),
    round(cm_nn$overall["Accuracy"], 4),
    round(cm_nn2$overall["Accuracy"], 4)
  ),
  Sensibilitate = c(
    round(cm_bin$byClass["Sensitivity"], 4),
    round(cm_cls$byClass["Sensitivity"], 4),
    round(cm_knn$byClass["Sensitivity"], 4),
    round(cm_nn$byClass["Sensitivity"], 4),
    round(cm_nn2$byClass["Sensitivity"], 4)
  ),
  Specificitate = c(
    round(cm_bin$byClass["Specificity"], 4),
    round(cm_cls$byClass["Specificity"], 4),
    round(cm_knn$byClass["Specificity"], 4),
    round(cm_nn$byClass["Specificity"], 4),
    round(cm_nn2$byClass["Specificity"], 4)
  )
)

print(comparatie)

ggplot(comparatie, aes(x = reorder(Model, Acuratete),
                       y = Acuratete, fill = Model)) +
  geom_bar(stat = "identity", alpha = 0.85, show.legend = FALSE) +
  geom_text(aes(label = round(Acuratete, 3)),
            hjust = -0.1, size = 3.5) +
  coord_flip() +
  ylim(0, 1.05) +
  scale_fill_brewer(palette = "Set2") +
  labs(title = "Comparatie acuratete modele de clasificare",
       x = "", y = "Acuratete") +
  theme_minimal()



