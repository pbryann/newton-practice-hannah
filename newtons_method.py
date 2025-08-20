import numpy as np
from scipy.misc import derivative
import pdb

# x_t = x_t_1 - f'(x_t_1)/f"(x_t_1)

# f is a function


def f(x):
    return x**5 - x**3 + x**2 + 1


def derivative_def(f, x, epsilon=1e-6):
    return (f(x + epsilon) - f(x)) / epsilon


def optimize(x0, function):
    """
    Run Newton's method to minimize a function. 
    Parameters: 
    x0 = starting value 
    f = function 
    """
    
    iteration_number = 0
    if iteration_number == 0:
        x_t_1 = x0
        x_t = x_t_1 - derivative_def(function, x_t_1) / derivative(function, x_t_1, n=2)
        iteration_number += 1
    if np.sqrt(x_t - x_t_1) < 0.00000001:
        print(iteration_number, x_t)
    else:
        x_t_1 = x_t
        x_t = x_t_1 - derivative_def(function, x_t_1) / derivative(function, x_t_1, n=2)
        while np.sqrt(abs(x_t - x_t_1)) > 0.00000001:
            x_t_1 = x_t
            pdb.set_trace()
            x_t = x_t_1 - derivative_def(function, x_t_1) / derivative(
                function, x_t_1, n=2
            )
            iteration_number += 1
    return (x_t, x_t_1, np.sqrt(x_t - x_t_1), iteration_number)


newtons_method(1, f)


# x_1 = x_0 - derivative_def(function,x_t_1)/derivative(f, derivative_def(function, x_t_1))
# That's what the top chunk does

# if np.sqrt(x_t-x_t_1)<.001: then we are doe

# else

# x_t_1 much not be x_t
# and we have to solve for x_t #
