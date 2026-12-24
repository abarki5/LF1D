from pathlib import Path
import sympy as sp

d = sp.Symbol('d', real=True)
R = sp.Rational

# xi, p, k0 Gc/sigma_c^2, wc sigma_c/Gc
cases = {
    'Linear': (R(1), R(2), -R(1, 2), R(2)),
    'Cornelissen': (R(1, 2), R(2), -R(6773, 5000), R(51361, 10000)),
    'Exponential': (R(19, 20), R(5, 2), -R(1), sp.oo),
    'Hyperbolic': (R(9, 10), R(4), -R(2), sp.oo),
}


def polynomials(xi, p, k0, wc):
    c = (xi + 2)/3
    a2 = 1/xi - 1
    a3 = -xi/(1 - xi)*(4*k0*xi/c + p) if xi != 1 else R(0)
    a4 = ((c*wc/2)**2/xi - 1 - a2 - a2*a3)/(a2*a3) if p == 2 and a2*a3 != 0 else R(0)
    P = 1 + a2*d + a2*a3*d**2 + a2*a3*a4*d**3

    # t' = B/(1-d^2)^(p+1), t'' = N/(1-d^2)^(p+2)
    D = 1 - d**2
    B = sp.expand(D*(P + d*sp.diff(P, d)) + 2*p*d**2*P)
    N = sp.expand(D*sp.diff(B, d) + 2*(p + 1)*d*B)
    Ahat = sp.expand(2*B**2 - d*P*N)
    return c, a2, a3, a4, Ahat, N


def bernstein(poly, n):
    # Conversion from the monomial basis to Bernstein coefficients.
    poly = sp.Poly(poly, d, domain=sp.QQ)
    return [sum(poly.nth(i)*sp.binomial(k, i)/sp.binomial(n, i)
                for i in range(k + 1)) for k in range(n + 1)]


def reconstruct(b):
    n = len(b) - 1
    return sp.expand(sum(b[k]*sp.binomial(n, k)*d**k*(1 - d)**(n - k)
                         for k in range(n + 1)))


if __name__ == '__main__':
    folder = Path(__file__).parent / 'output'
    folder.mkdir(exist_ok=True)

    # Linear law: direct maximization as in the article.
    _, _, _, _, Ahat, N = polynomials(*cases['Linear'])
    F = sp.cancel(N*(1 - d**2)**2/Ahat)
    critical = [r for r in sp.nroots(3*d**6 + d**4 + 5*d**2 - 1)
                if r.is_real and 0 < r < 1]
    assert len(critical) == 1
    d_star = critical[0]
    a1_star = F.subs(d, d_star)
    assert R(185, 100) > a1_star
    lines = [f'Linear: d* = {float(d_star):.6f}, a1* = {float(a1_star):.6f}',
             f'Conservative bound ell/lch <= {float(2/R(185, 100)):.6f}', '']

    for name in ('Cornelissen', 'Exponential', 'Hyperbolic'):
        xi, p, k0, wc = cases[name]
        c, a2, a3, a4, Ahat, N = polynomials(xi, p, k0, wc)
        if p.is_integer:
            Q = sp.expand(N*(1 - d**2)**p)
        else:
            # N >= 0 and (1-d^2)^p <= (1-d^2)^2 for p >= 2.
            assert p >= 2 and all(v >= 0 for v in sp.Poly(N, d).all_coeffs())
            Q = sp.expand(N*(1 - d**2)**2)

        n = max(sp.degree(Ahat, d), sp.degree(Q, d))
        b_A = bernstein(Ahat, n)
        b_Q = bernstein(Q, n)
        assert reconstruct(b_A) == Ahat and reconstruct(b_Q) == Q
        assert all(b > 0 for b in b_A)
        ratios = [q/a for a, q in zip(b_A, b_Q)]
        a1_star = max(ratios)
        assert all(a1_star*a - q >= 0 for a, q in zip(b_A, b_Q))

        a1_retained = {'Cornelissen': R(270, 100), 'Exponential': R(280, 100),
                       'Hyperbolic': R(344, 100)}[name]
        assert a1_retained >= a1_star
        ell_bound = 2*xi/(c*a1_retained)
        lines += [name, f'xi={xi}, p={p}, c={c}, a2={a2}, a3={a3}, a4={a4}',
                  f'Ahat = {Ahat}', f'N = {N}', f'Q = {Q}', f'Degree: {n}',
                  'k | b_A | b_Q | b_Q/b_A']
        lines += [f'{k} | {a} | {q} | {q/a}' for k, (a, q) in enumerate(zip(b_A, b_Q))]
        lines += [f'a1* = {a1_star} = {float(a1_star):.10f}',
                  f'Conservative a1 >= {float(a1_retained):.2f}',
                  f'Conservative ell/lch <= {float(ell_bound):.10f}', '']
        print(f'{name}: a1* = {float(a1_star):.6f}, ell/lch <= {float(ell_bound):.6f}')

    print(lines[0])
    (folder / 'Bernstein.txt').write_text('\n'.join(lines) + '\n')
