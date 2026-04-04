"""
teoria_jocurilor.py
===================
Rezolvarea problemelor de Teoria Jocurilor (strategii mixte).

LOGICA (cf. Seminar 5 CO):
    PAS 1 — Calculam V1 = max(min pe coloane) si V2 = min(max pe randuri)
              - Daca V1 = V2  ->  joc cu punct de echilibru pur (solutie initiala)
              - Daca V1 < V2  ->  nu exista punct de echilibru pur
                                  -> se determina strategii mixte optime

    PAS 2 — Construim PLB (MAX) pentru jucatorul B
              si rezolvam cu ASP (Algoritmul Simplex Primal)
              PLA (MIN) se deduce din dualitate:
                  solutia optima pentru A se citeste din linia Delta_j a PLB la I_STOP

    PAS 3 — Calculam:
              V  = 1 / g_max  (valoarea jocului)
              x_opt = V * x_A  (strategia mixta optima a lui A)
              y_opt = V * y_B  (strategia mixta optima a lui B)
              Verificare: sum(x_opt) = 1, sum(y_opt) = 1
                          V = x_opt * Q * y_opt
"""

import numpy as np
import programare_liniara as pl


# =============================================================================
#  PAS 1 — Verificare punct de echilibru pur
# =============================================================================

def calcul_V1_V2(Q):
    """
    Calculeaza V1 = max{min_j q_ij} (strategia MAX-MIN a lui A)
    si        V2 = min{max_i q_ij} (strategia MIN-MAX a lui B).

    Returneaza (V1, V2, alpha_list, beta_list) unde:
        alpha_list — lista valorilor min pe fiecare rand (pentru A)
        beta_list  — lista valorilor max pe fiecare coloana (pentru B)
    """
    Q = np.array(Q, dtype=float)
    m, n = Q.shape

    # alpha_i = min pe randul i (cel mai rau caz pentru A daca joaca randul i)
    alpha = [min(Q[i, :]) for i in range(m)]
    # beta_j = max pe coloana j (cel mai rau caz pentru B daca joaca coloana j)
    beta  = [max(Q[:, j]) for j in range(n)]

    V1 = max(alpha)
    V2 = min(beta)

    return V1, V2, alpha, beta


def verificare_echilibru_pur(Q):
    """
    PAS 1: Verifica daca jocul admite punct de echilibru pur.

    Afiseaza tabelul cu alpha si beta, V1 si V2.
    Returneaza True daca V1 = V2, False daca V1 < V2.
    """
    Q = np.array(Q, dtype=float)
    m, n = Q.shape

    V1, V2, alpha, beta = calcul_V1_V2(Q)

    print("\n" + "="*60)
    print("  PAS 1 — VERIFICARE PUNCT DE ECHILIBRU PUR")
    print("="*60)

    # Afisam tabelul cu alpha si beta
    print(f"\n  {'':>6}", end="")
    for j in range(n):
        print(f"  b{j+1:>4}", end="")
    print(f"  {'alpha_i':>8}  (min rand)")

    for i in range(m):
        print(f"  a{i+1:>4}", end="")
        for j in range(n):
            print(f"  {Q[i,j]:>6.4g}", end="")
        print(f"  {alpha[i]:>8.4g}")

    print(f"\n  {'beta_j':>6}", end="")
    for j in range(n):
        print(f"  {beta[j]:>6.4g}", end="")
    print(f"  (max coloana)")

    print(f"\n  V1 = max{{alpha_i}} = max{{{', '.join(str(round(a,4)) for a in alpha)}}} = {round(V1,4)}")
    print(f"  V2 = min{{beta_j}}  = min{{{', '.join(str(round(b,4)) for b in beta)}}} = {round(V2,4)}")

    epsilon = 1e-8
    if abs(V1 - V2) < epsilon:
        print(f"\n  [V] V1 = V2 = {round(V1,4)} => PUNCT DE ECHILIBRU PUR")

        # Gasim toate perechile (i, j) cu q_ij = V (punct de sa)
        puncte_sa = [(i, j) for i in range(m) for j in range(n)
                     if abs(Q[i, j] - V1) < epsilon
                     and abs(alpha[i] - V1) < epsilon
                     and abs(beta[j] - V1) < epsilon]

        print(f"\n  Strategiile optime sunt strategii PURE:")
        for (i, j) in puncte_sa:
            print(f"    Punct de sa: (a{i+1}, b{j+1}),  q_{{a{i+1},b{j+1}}} = {round(Q[i,j],4)}")

        print(f"\n  Valoarea jocului: V = {round(V1,4)}")

        # Strategia optima A: x_i = 1 pt randurile care realizeaza V1, 0 restul
        x_opt = [0] * m
        for (i, j) in puncte_sa:
            x_opt[i] = 1
        # normalizam daca mai multe randuri
        nr_a = sum(x_opt)
        x_opt_norm = [round(v / nr_a, 6) for v in x_opt]
        print(f"\n  Strategia optima A (MIN):")
        x_str = ", ".join(f"x{i+1}={x_opt_norm[i]}" for i in range(m))
        print(f"    x_opt = ({x_str})")
        for i in range(m):
            if x_opt_norm[i] > 0:
                print(f"    => Jucatorul A adopta strategia a{i+1} cu probabilitatea"
                      f" x{i+1}={x_opt_norm[i]} ({round(x_opt_norm[i]*100,1)}%)")
            else:
                print(f"       (nu adopta strategia a{i+1}, x{i+1}=0)")

        # Strategia optima B: y_j = 1 pt coloanele care realizeaza V2, 0 restul
        y_opt = [0] * n
        for (i, j) in puncte_sa:
            y_opt[j] = 1
        nr_b = sum(y_opt)
        y_opt_norm = [round(v / nr_b, 6) for v in y_opt]
        print(f"\n  Strategia optima B (MAX):")
        y_str = ", ".join(f"y{j+1}={y_opt_norm[j]}" for j in range(n))
        print(f"    y_opt = ({y_str})")
        for j in range(n):
            if y_opt_norm[j] > 0:
                print(f"    => Jucatorul B adopta strategia b{j+1} cu probabilitatea"
                      f" y{j+1}={y_opt_norm[j]} ({round(y_opt_norm[j]*100,1)}%)")
            else:
                print(f"       (nu adopta strategia b{j+1}, y{j+1}=0)")

        return True, V1
    else:
        print(f"\n  [!] V1 < V2 ({round(V1,4)} < {round(V2,4)}) => NU exista punct de echilibru pur.")
        print(f"      Se determina strategii mixte optime, V in [{round(V1,4)}, {round(V2,4)}].")
        return False, (V1, V2)


# =============================================================================
#  PAS 2 — Construirea PLB si PLA
# =============================================================================

def construieste_PLB(Q):
    """
    Construieste PLB (problema de MAX pentru jucatorul B).

    Din matricea jocului Q (m x n):
        max g(y) = y1 + y2 + ... + yn
        s.t.  sum_j q_ij * yj <= 1,  i = 1..m     (cate o restrictie per rand din Q)
              yj >= 0,  j = 1..n
    """
    Q = np.array(Q, dtype=float)
    m, n = Q.shape

    print("\n" + "="*60)
    print("  PAS 2 — PLB (MAX) pentru jucatorul B")
    print("="*60)
    print(f"\n  (1) max g(y) = " + " + ".join(f"y{j+1}" for j in range(n)))
    print(f"\n  (2) Restrictii (<= 1):")
    for i in range(m):
        termeni = " + ".join(f"{Q[i,j]:g}*y{j+1}" for j in range(n))
        print(f"      {termeni} <= 1")
    print(f"\n  (3) y_{{1,{n}}} >= 0")

    functie_str = "max f(x) = " + "+".join(f"x{j+1}" for j in range(n))
    restrictii_list = []
    for i in range(m):
        termeni = "+".join(f"{Q[i,j]:g}*x{j+1}" for j in range(n))
        restrictii_list.append(f"{termeni}<=1")

    return functie_str, restrictii_list, n  # n = nr variabile originale (y1..yn)


def construieste_PLA_din_dualitate(Q):
    """
    Afiseaza PLA (problema de MIN pentru jucatorul A) dedusa prin dualitate din PLB.

    Conform conventiei din curs:
        min f(x) = x1 + x2 + ... + xn
        s.t.  sum_j q_ij * xj >= 1,  i = 1..m     (restrictii tip >=, din randurile lui Q)
              xj >= 0,  j = 1..n

    Nota: solutia PLA se citeste direct din linia Delta_j a PLB la I_STOP
          (proprietatea dualitatii stricte).
    """
    Q = np.array(Q, dtype=float)
    m, n = Q.shape

    print("\n" + "="*60)
    print("  PLA (MIN) pentru jucatorul A — dedusa prin dualitate")
    print("="*60)
    print(f"\n  (1) min f(x) = " + " + ".join(f"x{i+1}" for i in range(m)))
    print(f"\n  (2) Restrictii (>= 1):")
    for j in range(n):
        termeni = " + ".join(f"{Q[i,j]:g}*x{i+1}" for i in range(m))
        print(f"      {termeni} >= 1")
    print(f"\n  (3) x_{{1,{m}}} >= 0")
    print(f"\n  [OBS] Solutia PLA se citeste din linia Delta_j la I_STOP al PLB.")


# =============================================================================
#  PAS 3 — Calculul valorii jocului si strategiilor mixte optime
# =============================================================================

def calcul_solutie_joc(y_B, g_max, x_A_din_delta, f_min, Q, m, n):
    """
    PAS 3: Calculeaza si afiseaza solutia jocului.

    Parametri:
        y_B            — vectorul solutiei PLB (y1..yn, variabile auxiliare)
        g_max          — valoarea optima a PLB (g_max = sum y_j)
        x_A_din_delta  — valorile xi citite din Delta_j la I_STOP al PLB
        f_min          — valoarea optima a PLA (= g_max prin dualitate)
        Q              — matricea jocului
        m, n           — dimensiuni matrice
    """
    print("\n" + "="*60)
    print("  PAS 3 — SOLUTIA JOCULUI")
    print("="*60)

    epsilon = 1e-8
    if abs(g_max) < epsilon:
        print("\n  [!] g_max = 0, nu se poate calcula V = 1/g_max.")
        return

    V = 1.0 / g_max
    print(f"\n  V = 1 / g_max = 1 / {round(g_max, 6)} = {round(V, 6)}")
    print(f"  V = 1 / f_min = 1 / {round(f_min, 6)} = {round(1.0/f_min, 6)}")
    print(f"\n  => Valoarea jocului: V = {round(V, 6)}")

    # -------------------------------------------------------------------------
    # Conventie (cf. curs):
    #   y_B   = variabilele PLB  -> strategia nenormalizata a lui A (m componente)
    #   x_A   = slack-urile PLB  -> strategia nenormalizata a lui B (n componente)
    #
    #   x_A_opt = V * y_B   (strategia mixta optima A, m componente)
    #   y_B_opt = V * x_A   (strategia mixta optima B, n componente)
    # -------------------------------------------------------------------------

    # Strategia mixta optima a lui A: x_opt = V * x_A  (m componente)
    x_opt = [round(V * x_A_din_delta[i], 6) for i in range(m)]
    print(f"\n  Strategia mixta optima A (MIN):")
    print(f"    x_opt = V * x_A = {round(V,6)} * {[round(v,6) for v in x_A_din_delta]}")
    for i in range(m):
        print(f"    a{i+1} -> x{i+1} = {x_opt[i]}  ({round(x_opt[i]*100,2)}%)")

    # Strategia mixta optima a lui B: y_opt = V * y_B  (n componente)
    y_opt = [round(V * y_B[j], 6) for j in range(n)]
    print(f"\n  Strategia mixta optima B (MAX):")
    print(f"    y_opt = V * y_B = {round(V,6)} * {[round(v,6) for v in y_B]}")
    for j in range(n):
        print(f"    b{j+1} -> y{j+1} = {y_opt[j]}  ({round(y_opt[j]*100,2)}%)")

    # Verificare
    print(f"\n  VERIFICARE:")

    # Suma probabilitati A
    suma_x = sum(x_opt)
    termeni_x = " + ".join(str(round(v, 6)) for v in x_opt)
    print(f"    sum(x_opt) = {termeni_x} = {round(suma_x, 6)} {'[V]' if abs(suma_x - 1) < 1e-4 else '[!]'}")

    # Suma probabilitati B
    suma_y = sum(y_opt)
    termeni_y = " + ".join(str(round(v, 6)) for v in y_opt)
    print(f"    sum(y_opt) = {termeni_y} = {round(suma_y, 6)} {'[V]' if abs(suma_y - 1) < 1e-4 else '[!]'}")

    # Verificare V = x_opt * Q * y_opt cu afisare detaliata
    Q_arr = np.array(Q, dtype=float)
    x_vec = np.array(x_opt)
    y_vec = np.array(y_opt)

    # Pasul 1: q = Q * y_opt  (vector coloana m x 1)
    q_vec = Q_arr @ y_vec
    print(f"\n    Calcul V = x_opt * Q * y_opt:")
    print(f"    Pasul 1: Q * y_opt =")
    for i in range(m):
        termeni_rand = " + ".join(
            f"{Q_arr[i,j]:g}*{round(y_opt[j],6)}" for j in range(n)
        )
        print(f"      rand a{i+1}: {termeni_rand} = {round(q_vec[i], 6)}")

    # Pasul 2: V = x_opt * q
    V_verificat = float(x_vec @ q_vec)
    termeni_final = " + ".join(
        f"{round(x_opt[i],6)}*{round(q_vec[i],6)}" for i in range(m)
    )
    print(f"    Pasul 2: x_opt * (Q*y_opt) = {termeni_final}")
    print(f"           = {round(V_verificat, 6)} {'[V]' if abs(V_verificat - V) < 1e-4 else '[!]'}")

    return V, x_opt, y_opt


# =============================================================================
#  FUNCTIA PRINCIPALA — rezolva un joc matriceal complet
# =============================================================================

def rezolva_joc(Q_input, nume_joc=""):
    """
    Rezolva complet un joc matriceal:
        - PAS 1: verifica echilibru pur
        - PAS 2: construieste si rezolva PLB (MAX) cu ASP
        - PAS 3: calculeaza V, x_opt, y_opt si verifica

    Parametru:
        Q_input — matricea jocului (lista de liste sau numpy array)
        nume_joc — string optional pentru identificare
    """
    Q = np.array(Q_input, dtype=float)
    m, n = Q.shape

    print("\n" + "="*60)
    if nume_joc:
        print(f"  JOC: {nume_joc}")
    print(f"  Matricea jocului Q ({m}x{n}):")
    print("="*60)
    for i in range(m):
        print(f"    a{i+1}: {[float(v) for v in Q[i]]}")

    # =========================================================================
    # PAS 1
    # =========================================================================
    are_echilibru, val = verificare_echilibru_pur(Q)

    if are_echilibru:
        V = val
        # Reconstruim x_opt si y_opt din rezultatul verificarii
        # (sunt deja calculate in verificare_echilibru_pur si afisate acolo)
        # Le recalculam pentru return consistent
        epsilon = 1e-8
        alpha = [min(Q[i, :]) for i in range(m)]
        beta  = [max(Q[:, j]) for j in range(n)]
        puncte_sa = [(i, j) for i in range(m) for j in range(n)
                     if abs(Q[i, j] - V) < epsilon
                     and abs(alpha[i] - V) < epsilon
                     and abs(beta[j] - V) < epsilon]
        x_flags = [0] * m
        y_flags = [0] * n
        for (i, j) in puncte_sa:
            x_flags[i] = 1
            y_flags[j] = 1
        nr_a = max(sum(x_flags), 1)
        nr_b = max(sum(y_flags), 1)
        x_opt = [round(v / nr_a, 6) for v in x_flags]
        y_opt = [round(v / nr_b, 6) for v in y_flags]

        print(f"\n  Solutia jocului (echilibru pur):")
        print(f"    x_A = ({', '.join(f'x{i+1}={x_opt[i]}' for i in range(m))})")
        print(f"    y_B = ({', '.join(f'y{j+1}={y_opt[j]}' for j in range(n))})")
        print(f"    V   = {round(V, 6)}")
        return V, x_opt, y_opt

    # =========================================================================
    # PAS 2 — PLB (MAX)
    # =========================================================================
    construieste_PLA_din_dualitate(Q)
    functie_str, restrictii_list, n_var = construieste_PLB(Q)

    print(f"\n  Rezolvam PLB cu ASP...")

    # Parsam functia obiectiv
    optim, n_orig, x_names, c = pl.parsare_conditie_1(functie_str)

    # Parsam restrictiile — simulam input
    import io, sys
    restrictii_input = f"{len(restrictii_list)}\n" + "\n".join(restrictii_list) + "\n"
    sys.stdin = io.StringIO(restrictii_input)

    (A, b, semne, x_nou, c_nou,
     A_vechi, x_vechi, c_vechi, semne_vechi,
     z_names) = pl.parsare_conditie_2(x_names, optim, c)

    sys.stdin = sys.__stdin__

    print(f"\n  Variabile PLB: {x_nou}")
    print(f"  c extins:      {[round(v,4) for v in c_nou]}")

    c_arr = np.array(c_nou, dtype=float)
    b_initial = b.copy()
    A_vechi_ext = A.copy()

    # Rulam ASP
    rezultat = pl.simplex_primal(
        A, b, c_arr, optim,
        x_names=x_nou, n_orig=n_orig,
        A_vechi_ext=A_vechi_ext,
        b_initial=b_initial,
        z_names=z_names,
        exploreaza_om=False
    )

    if rezultat[0] is None:
        print("\n  [!] PLB nu are solutie finita.")
        return None, None, None

    A_fin, b_fin, indici_baza, cb_fin = rezultat

    # =========================================================================
    # Citim solutia PLB: y_B = valorile variabilelor originale (y1..ym)
    # n_orig = m (nr variabile PLB = nr strategii ale lui A)
    # =========================================================================
    g_max = float(np.dot(cb_fin, b_fin))

    y_B = []
    print(f"\n  Solutia PLB (y_B):")
    for j in range(n_orig):  # n_orig = n (nr variabile = nr strategii B)
        if j in indici_baza:
            pos = indici_baza.index(j)
            val_y = float(b_fin[pos])
        else:
            val_y = 0.0
        y_B.append(val_y)
        print(f"    y{j+1} = {round(val_y, 6)}")
    print(f"    g_max = {round(g_max, 6)}")

    # Delta_j pentru slack-uri (coloanele n_orig..n_orig+m-1) = x_i nenormalizat al lui A
    print(f"\n  Solutia PLA (x_A citita din Delta_j la I_STOP):")

    cb = np.array([c_arr[idx] for idx in indici_baza])
    zj = [float(np.dot(cb, A_fin[:, j])) for j in range(A_fin.shape[1])]
    delta_fin = [float(c_arr[j]) - zj[j] for j in range(A_fin.shape[1])]

    x_A = []
    for i in range(m):
        idx_slack = n_orig + i
        if idx_slack < len(delta_fin):
            x_A_val = abs(delta_fin[idx_slack])
        else:
            x_A_val = 0.0
        x_A.append(x_A_val)
        print(f"    x{i+1} = |Delta_{idx_slack+1}| = {round(x_A_val, 6)}")

    f_min = g_max  # dualitate stricta: f_min = g_max

    # =========================================================================
    # PAS 3
    # =========================================================================
    rezultat_joc = calcul_solutie_joc(y_B, g_max, x_A, f_min, Q, m, n)

    return rezultat_joc