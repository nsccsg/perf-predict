def nearest_power_of_2(n: int) -> int:
    """
    Helper function to find the nearest power of 2 -lt n
    and returns 2**i where 2**i <= n.

    0(1) in time and space as we use the principal of
    MSF (most sig bits).

    Args:
        n (int): The target number
    """
    if n <= 0:
        return 0
    return 1 << (n.bit_length() - 1)


def remove_odd_factors(n: int) -> int:
    """
    We can rethink this problem as for
    n = 2^k * m (where m is odd),
    we want 2^k.

    This is 0(1) in Space and Time and also
    called finding the lowest set bit (LSB).

    Explanation:
        n= 100 = 4 * 5 * 5

        100     = 0110 0100
        NOT 100 = 1001 1011
        -100    = NOT 100 + 1
                = 1001 0100

        0110 0100
        1001 0100 &
        -----------
        0000 0100

        Therefore the LSB = 2^2 = 4

    Args:
        n: The integer to process.

    Returns:
        The largest power of two that divides n. Returns 0 if n is 0.
    """
    return n & -n


def remove_general_factors(n: int, fac: int) -> int:
    """
    When fac==2, defaults to remove_odd_factors(), which is 0(1).
    Otherwise, this function is 0(log(fac)n) in time, 0(1) in space.

    Args:
        n: The integer to process
        fac: A prime numberfunc

    Returns:
        fac**k such that fac**k * m = n, where m is the product
        of the other factors that make up n. Returns 0 if n is 0.
    """
    if n == 0:
        return 0
    if fac == 2:
        return remove_odd_factors(n)

    res = 1
    while n % fac == 0:
        n //= fac
        res *= fac
    return res
