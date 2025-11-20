import numpy as np
from scipy.stats import norm


def black_scholes_call(S0, K, r, T, sigma):
  
    """
    Price of a European call option using the Black–Scholes formula.

    Parameters
    ----------
    S0 :     Current underlying price.
    K :      Strike price.
    r :      Risk-free rate.
    T :      Time to maturity in years.
    sigma :  Volatility (annualized standard deviation).
    """
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    call = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call


def black_scholes_put(S0, K, r, T, sigma):
    """
    Price of a European put option using the Black–Scholes formula.
    """

    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    put = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    return put


# Example
if __name__ == "__main__":
    S0 = 100   
    K = 100    
    r = 0.02   
    sigma = 0.20  
    T = 1      

    call = black_scholes_call(S0, K, r, T, sigma)
    put = black_scholes_put(S0, K, r, T, sigma)

    print(f"Call price: {call:.4f}")
    print(f"Put price : {put:.4f}")
