import numpy as np
import math

class LogisticRegression():
    def __init__(self, learning_rate = 0.01, iterations = 10000, threshold=0.5):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.threshold = threshold

        # initialize parameters
        self.weights = None
        self.bias = None

        # mean and std for further normalization of age
        self.age_mean = None
        self.age_std = None

    def calculate_z(self,X):
        Z = np.dot(X,self.weights) + self.bias
        return Z
    
    def sigmoid(self,Z):
        g_z = 1/(1+np.exp(-Z))
        return g_z

    def predict(self,X):
        Z = self.calculate_z(X)
        probability = self.sigmoid(Z)

        prediction = (probability>= self.threshold).astype(int)

        return prediction, probability

    def cost_function(self,X,y):
        cost = 0
        m = X.shape[0]
        # formula: J_wb = -1/m*sum(0 to m): [y_i*log(y_pi) + (1-y_i)*log(1-y_pi)]

        _,f_wb = self.predict(X)
        for i in range(m):
            cost = cost + (y[i]*(math.log(f_wb[i])) + (1-y[i])*math.log(1-f_wb[i]))
        cost = -(1/m)*cost

        return cost

    def gradient_function(self,X,y):
        n = X.shape[1] # no. of training features
        m = X.shape[0] # no. of training examples

        dj_dw = np.zeros(n)
        dj_db = 0

        for i in range(m):
            _,f_wb_i = self.predict(X[i])
            err_i = f_wb_i - y[i]
            for j in range(n):
                dj_dw[j] = dj_dw[j] + err_i*X[i,j]
            dj_db = dj_db + err_i

        dj_dw = dj_dw/m
        dj_db = dj_db/m

        return dj_dw, dj_db

    def fit(self,X_train,y_train):
        self.weights = np.zeros(X_train.shape[1])
        self.bias = 0

        n_iters = self.iterations
        alpha = self.learning_rate

        J_history = []
        # gradient descent   
    
        for i in range(n_iters):
            dj_dw, dj_db = self.gradient_function(X_train,y_train)
            J_history.append(self.cost_function(X_train,y_train)) # record cost function for plotting

            self.weights = self.weights - alpha*dj_dw
            self.bias = self.bias - alpha*dj_db

        return J_history