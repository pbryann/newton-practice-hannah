import numpy as np
from scipy.misc import derivative

#x_t = x_t_1 - f'(x_t_1)/f"(x_t_1)

#f is a function 

def f(x):
    return x**3 +1 

#accept a starting value, , and the function, , to optimize


#Version 1 using scipy 
# x_value = 3
# iteration_number = 0
# while x_value > 1: 
#     first_derivative = derivative(f, x_value, n = 1)
#     second_derivative = derivative(f,x_value, n = 2)
#     x_value = x_value - first_derivative/second_derivative
#     iteration_number+=1
# print(x_value, iteration_number)

def derivative_def(f, x, epsilon = 1e-6):
    return((f(x+epsilon)-f(x)/epsilon))
#Version 2 using derivative 
x_0 = 5 
iteration_number = 0 
x_t=0
if iteration_number ==0:
    x_t = x_0 - derivative_def(f,x_0)/derivative(f, derivative_def(f, x_0))
    if np.sqrt(x_t-x_0)<.001:
        iteration_number+=1
        print(iteration_number,x_t)
        x_t_1 = x_t
while np.sqrt(x_t-x_t_1)>.0001:
    x_t = x_t - derivative_def(f,x_t_1)/derivative(f, derivative_def(f, x_t_1))
    iteration_number+=1

print(iteration_number, x_t)