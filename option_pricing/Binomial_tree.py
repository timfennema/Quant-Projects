import numpy as np
    

def option_price(S0, strike, number_of_steps, r, sigma, T, option_type="C", american=False):
    """
    Binomial tree option pricer 

    Parameters
    ----------
    S0 :               Initial underlying price.
    strike :           Strike price.
    number_of_steps :  Number of time steps in the tree.
    r :                Annual risk-free interest rate.
    sigma :            Annualized volatility.
    T :                Time to maturity in years.
    option_type :      'C' for call, 'P' for put.
    american :         If True, American option.

    """

    # parameters 
    delta_t = T / number_of_steps
    u = np.exp(sigma * np.sqrt(delta_t))
    d = 1.0 / u
    disc = np.exp(-r * delta_t)
    q = (np.exp(r * delta_t) - d) / (u - d)  # risk-neutral probability

    # Stock price tree 
    stock_tree = np.zeros((number_of_steps + 1, number_of_steps + 1))
    stock_tree[0, 0] = S0

    for i in range(1, number_of_steps + 1):
        for j in range(i + 1):
            stock_tree[j, i] = S0 * (u ** (i - j)) * (d ** j)

    # Option payoff at maturity 
    option_tree = np.zeros((number_of_steps + 1, number_of_steps + 1))

    for j in range(number_of_steps + 1):
        S_T = stock_tree[j, number_of_steps]
        if option_type == "C":
            option_tree[j, number_of_steps] = max(S_T - strike, 0.0)
        else:
            option_tree[j, number_of_steps] = max(strike - S_T, 0.0)

    # Backward induction 
    for i in range(number_of_steps - 1, -1, -1):
        for j in range(i + 1):
            hold_value = disc * (
                q * option_tree[j, i + 1] + (1.0 - q) * option_tree[j + 1, i + 1]
            )

            if american:
                S_ij = stock_tree[j, i]
                if option_type == "C":
                    intrinsic = max(S_ij - strike, 0.0)
                else:
                    intrinsic = max(strike - S_ij, 0.0)
                option_tree[j, i] = max(hold_value, intrinsic)
            else:
                option_tree[j, i] = hold_value

    return option_tree[0, 0]


if __name__ == "__main__":
    # Example 
    S0 = 100
    K = 100
    r = 0.02
    sigma = 0.20
    T = 1.0
    N = 50

    euro_put = option_price(S0, K, N, r, sigma, T, option_type="P", american=False)
    amer_put = option_price(S0, K, N, r, sigma, T, option_type="P", american=True)

    print(f"European put (N={N}): {euro_put:.4f}")
    print(f"American put  (N={N}): {amer_put:.4f}")
