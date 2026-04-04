"""
programare_liniara.py
=====================
Implementare Algoritm Simplex Primal cu metoda Big-M.
Structura corespunde exact pasilor  2 (CO) — ASP (Algoritmul Simplex Primal).

STRUCTURA ALGORITMULUI (cf. ):
    PAS 1  — Construirea PLS (Problema de Programare Liniara Standard)
               parsare_conditie_1()  ->  conditia (1): functia obiectiv
               parsare_conditie_2()  ->  conditia (2): restrictiile in forma standard
               parsare_conditie_3()  ->  conditia (3): conditii de nenegativitate

    PAS 2  — Tabelul Simplex (TS) + Solutia initiala a PL
               gaseste_indici_identitate()  -> identifica baza initiala B = {a_j: col. identitate}
               calculul Z^0, z_j, Delta_j in simplex_primal()

    PAS 3  — Iteratii Simplex: repeta pana la STOP
               TO(I_k, MAX/MIN)     ->  test_optimalitate()
               C_down_B (Coloana intra in Baza)  ->  criteriu_intrare_baza()
               C_up_B   (Coloana iese din Baza)  ->  criteriu_iesire_baza()
               Completare tabel nou  ->  pivotare()   [Regula patrat = Gauss-Jordan]

    CAZURI SPECIALE:
               Optim Infinit        ->  verificare_optim_infinit()
               Optim Multiplu       ->  verificare_optim_multiplu()
"""

import numpy as np
import re
from fractions import Fraction


def fmt_frac(v, max_denom=1000):
    """Converteste float la fractie simplificata (0.333... -> '1/3')."""
    try:
        f = Fraction(float(v)).limit_denominator(max_denom)
        if f.denominator == 1:
            return str(f.numerator)
        return f"{f.numerator}/{f.denominator}"
    except:
        return str(round(float(v), 6))


# =============================================================================
#  CONSTANTE  —  valoarea numerica pentru M (Big-M) din metoda penalizarii
# =============================================================================
M_MAX = -1000   # coeficient z in obiectiv pentru MAX
M_MIN =  1000   # coeficient z in obiectiv pentru MIN

# =============================================================================
#  CONSTANTA  —  numarul maxim de iteratii suplimentare pentru OPTIM MULTIPLU
#
#  La fiecare dintre aceste iteratii se determina o noua solutie de baza optima
#  si se realizeaza validarea matematica (Proba: S * X_B = b_initial).
#  Setati la 0 pentru a dezactiva cautarea solutiilor multiple.
# =============================================================================
MAX_ITER_OPTIM_MULTIPLU = 3


# =============================================================================
#  UTILITARE
# =============================================================================

def gaseste_indici_identitate(A):
    """
    -----------------------------------------------------------------------
    PAS 2 — Identificarea bazei initiale B din Tabelul Simplex (TS)
    -----------------------------------------------------------------------
    In tabelul simplex, baza initiala B este formata din coloanele care
    constituie matricea identitate I_m (vectorii unitari e_1, e_2, ..., e_m).

    Returneaza lista de indici [j_0, j_1, ..., j_{m-1}] astfel incat
    coloana j_k din A este vectorul unitar e_{k+1}.
    """
    epsilon = 1e-8
    n = len(A)
    m = len(A[0])
    harta = {}

    for j in range(m):
        coloana = [A[i][j] for i in range(n)]
        nr_unu  = sum(1 for v in coloana if abs(v - 1.0) < epsilon)
        nr_zero = sum(1 for v in coloana if abs(v)       < epsilon)

        if nr_unu == 1 and nr_zero == n - 1:
            idx_rand = next(i for i in range(n) if abs(coloana[i] - 1.0) < epsilon)
            if idx_rand not in harta:
                harta[idx_rand] = j

    if len(harta) != n:
        raise ValueError(
            f"Nu s-a putut determina o baza valida: "
            f"gasiti {len(harta)} din {n} coloane-unitate necesare. "
            f"Verificati ca matricea A contine o submatrice identitate."
        )

    return [harta[i] for i in range(n)]


def afisare_matrice(A, nume):
    print(f"\n{nume} =")
    for linie in A:
        print(linie)


def afisare_vector_coloana(v, nume):
    print(f"\n{nume} =")
    for elem in v:
        print(f"[ {elem} ]")


def afisare_vector_linie(v, nume):
    print(f"\n{nume} = [ {' | '.join(str(elem) for elem in v)} ]")


# =============================================================================
#  CRITERII SIMPLEX  —  PAS 3
# =============================================================================

def test_optimalitate(delta, optim):
    """
    TO(I_k, MAX/MIN): returneaza True daca optimul a fost atins.
        MAX: toti Delta_j <= 0
        MIN: toti Delta_j >= 0
    """
    epsilon = 1e-8
    if optim == "max":
        return all(d <= epsilon for d in delta)
    else:
        return all(d >= -epsilon for d in delta)


def criteriu_intrare_baza(delta, c, optim, A=None, b=None):
    """
    C_down_B: returneaza indicele coloanei care intra in baza.
        MAX: Delta_p = max{Delta_j > 0}
        MIN: Delta_p = min{Delta_j < 0}

    Departajare la egalitate Delta:
        1. Coeficientul c_j cel mai favorabil
        2. MAX-MIN rule: coloana cu Theta_min CEL MAI MARE (conventie foaie)
        3. Fallback: indicele cel mai mare
    """
    epsilon = 1e-8
    val_tinta = max(delta) if optim == "max" else min(delta)
    indici    = [i for i, v in enumerate(delta) if abs(v - val_tinta) < epsilon]

    val_c_tinta = max(c[i] for i in indici) if optim == "max" else min(c[i] for i in indici)
    indici_c = [i for i in indici if abs(c[i] - val_c_tinta) < epsilon]

    if len(indici_c) == 1:
        return indici_c[0]

    # MAX-MIN rule: alege coloana cu Theta_min CEL MAI MARE
    if A is not None and b is not None:
        def theta_min_col(j):
            col = A[:, j]
            rapoarte = [b[i]/col[i] if col[i] > epsilon else float('inf')
                        for i in range(len(b))]
            return min(rapoarte)

        theta_mins = {j: theta_min_col(j) for j in indici_c}
        finite = [j for j in indici_c if theta_mins[j] < float('inf')]
        if finite:
            theta_max = max(theta_mins[j] for j in finite)
            candidati = [j for j in finite if abs(theta_mins[j] - theta_max) < epsilon]
            return min(candidati)  # la egalitate Theta_min: indice minim

    return max(indici_c)


def criteriu_iesire_baza(A, termeni_liberi, index_intrare, indici_baza, x_names=None, z_names=None, prefer_indice_maxim=False):
    """
    C_up_B: returneaza randul r al variabilei care iese din baza.

    Theta_i = X_B_i / a_{ip},  a_{ip} > 0.
    Returneaza None daca nu exista element pozitiv (Optim Infinit).

    Departajare la egalitate Theta (solutie degenerata):
    -----------------------------------------------------------------------
    Metoda Charnes (perturbatiilor):

        Cand min{Theta_i} este atins de mai multe randuri I_egal = {i1, i2, ...},
        se construiesc sirurile de rapoarte pentru fiecare rand i din I_egal:

            R_i = [ a_{i,0}/a_{i,p},  a_{i,1}/a_{i,p},  ...,  a_{i,n}/a_{i,p} ]

        Se compara sirurile R_i LEXICOGRAFIC coloana cu coloana:
            - La prima coloana j unde valorile difera,
              iese randul cu valoarea mai MICA.
            - Daca toate coloanele sunt egale -> iese primul rand din I_egal.
    -----------------------------------------------------------------------
    """
    m         = A.shape[0]
    n         = A.shape[1]
    col_pivot = A[:, index_intrare]
    rapoarte  = np.full(m, np.inf)
    epsilon   = 1e-8

    for i in range(m):
        if col_pivot[i] > epsilon:
            rapoarte[i] = termeni_liberi[i] / col_pivot[i]

    theta_min = np.min(rapoarte)
    if theta_min == np.inf:
        return None

    egali = [i for i in range(m) if abs(rapoarte[i] - theta_min) < epsilon]
    if len(egali) == 1:
        return egali[0]

    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    # DEPARTAJARE la egalitate Theta (conventie foaie):
    #
    # Cu artificiale in baza -> indice MAXIM (eliminare rapida artificiale)
    # Fara artificiale       -> Charnes (previne ciclarea, cf. foaie)
    # -------------------------------------------------------------------------
    are_artificiale_in_baza = z_names is not None and any(
        (x_names[indici_baza[i]] if x_names and indici_baza[i] < len(x_names) else None)
        in (z_names or [])
        for i in range(len(indici_baza))
    )

    if are_artificiale_in_baza:
        castigator = max(egali, key=lambda i: indici_baza[i])
        print(f"\n  [DEPARTAJARE] Theta_min={fmt_frac(theta_min)}, artificiale in baza."
              f" Iese a{indici_baza[castigator]+1} (indice maxim).")
        return castigator

    if prefer_indice_maxim and abs(theta_min) > epsilon:
        castigator = max(egali, key=lambda i: indici_baza[i])
        print(f"\n  [DEPARTAJARE] Theta_min={fmt_frac(theta_min)} > 0, egalitate."
              f" Iese a{indici_baza[castigator]+1} (indice maxim).")
        return castigator

    print(f"\n  [CHARNES] Theta_min={fmt_frac(theta_min)}, egalitate pe randurile: "
          f"{[f'R{i+1}(a{indici_baza[i]+1})' for i in egali]}")
    print(f"  [CHARNES] Se aplica metoda perturbatiilor (siruri de rapoarte):")

    siruri = {}
    for i in egali:
        siruri[i] = A[i, :] / col_pivot[i]
        sir_str = "  ".join(f"{fmt_frac(v):>8}" for v in siruri[i])
        print(f"  R{i+1}(a{indici_baza[i]+1} / {fmt_frac(col_pivot[i])}): [ {sir_str} ]")

    candidati = list(egali)
    for j in range(n):
        if len(candidati) == 1:
            break
        val_min_j = min(siruri[i][j] for i in candidati)
        candidati_noi = [i for i in candidati
                         if abs(siruri[i][j] - val_min_j) < epsilon]
        if len(candidati_noi) < len(candidati):
            eliminati = [f"R{i+1}" for i in candidati if i not in candidati_noi]
            ramasi    = [f"R{i+1}(a{indici_baza[i]+1})" for i in candidati_noi]
            print(f"  [CHARNES] Col j={j+1}: val_min={fmt_frac(val_min_j)}"
                  f" -> elim {eliminati} -> raman {ramasi}")
            candidati = candidati_noi

    castigator = max(candidati, key=lambda i: indici_baza[i])
    print(f"  [CHARNES] => Iese din baza: a{indici_baza[castigator]+1} "
          f"(randul {castigator+1})")
    return castigator


# =============================================================================
#  VERIFICARI CAZURI SPECIALE
# =============================================================================

def verificare_optim_infinit(A, delta, optim):
    """
    Returneaza (True, k) daca exista coloana k cu Delta favorabil si toata coloana <= 0.
    """
    epsilon = 1e-8
    for k, d in enumerate(delta):
        este_favorabil = (optim == "max" and d > epsilon) or \
                         (optim == "min" and d < -epsilon)
        if este_favorabil:
            if all(v <= epsilon for v in A[:, k]):
                return True, k
    return False, None


def verificare_optim_multiplu(A, delta, indici_baza, coloane_excluse=None, n_orig=None):
    """
    Returneaza (True, j) daca exista variabila ORIGINALA secundara cu Delta_j = 0 strict,
    care nu se afla in coloane_excluse (coloane deja intrate prin optim multiplu).

    Optim multiplu se verifica DOAR pentru variabilele originale (primele n_orig coloane).
    Variabilele auxiliare (slack, surplus, artificiale) sunt ignorate — Delta_j = 0
    pentru acestea e normal si nu indica optim multiplu.

    coloane_excluse — set() de indici j deja explorati prin optim multiplu.
    n_orig          — numarul de variabile originale (x1..xn); daca None, se verifica toate.
    """
    if coloane_excluse is None:
        coloane_excluse = set()
    epsilon = 1e-8
    n = A.shape[1]
    # Limitam cautarea la variabilele originale (daca n_orig e specificat)
    n_search = n_orig if n_orig is not None else n
    for j in range(n_search):
        if j not in indici_baza and j not in coloane_excluse:
            if abs(delta[j]) < epsilon:
                if any(float(A[i, j]) > epsilon for i in range(A.shape[0])):
                    return True, j
    return False, None


# =============================================================================
#  VALIDARE (PROBA)  —  S * X_B = b_initial
# =============================================================================

def afisare_proba(A_vechi, indici_baza, b_fin, b_initial, nr_solutie):
    """
    -----------------------------------------------------------------------
    Afiseaza validarea matematica: S * X_B = b_initial
    unde S = submatricea coloanelor bazei din A_vechi (tabelul de la I_0).

    A_vechi este tabelul COMPLET de la I_0 (inainte de orice pivotare).
    Coloanele bazei se iau din A_vechi dupa indicii din indici_baza,
    iar X_B sunt valorile variabilelor din baza la iteratia curenta.

    Parametri:
        A_vechi    — tabelul A de la I_0 (forma standard completa, nepivotata)
        indici_baza — lista indicilor coloanelor din baza curenta
        b_fin      — vectorul X_B (valorile variabilelor din baza)
        b_initial  — vectorul b original
        nr_solutie — numarul solutiei (1 = optima principala, 2/3/... = multiple)
    -----------------------------------------------------------------------
    """
    print(f"\n{'='*60}")
    if nr_solutie == 1:
        print("  PAS 3 — VALIDARE MATEMATICA (PROBA)  [Solutia 1]")
    else:
        print(f"  PAS 3 — VALIDARE MATEMATICA (PROBA)  [Solutia {nr_solutie} — Optim Multiplu]")
    print(f"{'='*60}")

    # S = coloanele din A_I0 (tabelul nepivottat) corespunzatoare bazei curente
    # Folosim doar coloanele care exista in A_vechi (evitam index out of bounds)
    n_cols_vechi = A_vechi.shape[1]
    indici_valizi = [idx for idx in indici_baza if idx < n_cols_vechi]
    S = A_vechi[:, indici_valizi]

    # X_B corespunzator (in ordinea indicilor valizi)
    xb_valide = np.array([b_fin[i] for i, idx in enumerate(indici_baza) if idx < n_cols_vechi])

    verificare_b = np.dot(S, xb_valide)

    print("\n  VIZUALIZARE PROBA (S * X_B = b_initial):")
    header = f"  {'Matricea S':^20}   {'X_B':^10}     {'Rezultat':^10}    {'b_init':^10}"
    print(header)
    print("  " + "-" * len(header))

    for i in range(S.shape[0]):
        s_row_str = "  ".join(f"{fmt_frac(val):>8}" for val in S[i])
        xb_val    = f"{fmt_frac(xb_valide[i]):>8}" if i < len(xb_valide) else f"{'':8}"
        res_val   = f"{fmt_frac(verificare_b[i]):>8}"
        b_init_val = f"{fmt_frac(b_initial[i]):>8}"

        mid     = S.shape[0] // 2
        sep_mul = "  x  " if i == mid else "     "
        sep_eq  = "  =  " if i == mid else "     "
        sep_tst = " ==? " if i == mid else "     "

        print(f"  [{s_row_str}] {sep_mul} [{xb_val}] {sep_eq} [{res_val}] {sep_tst} [{b_init_val}]")

    if np.allclose(verificare_b.flatten(), b_initial.flatten(), atol=1e-6):
        print("\n  [V] PROBA REUSITA: S * X_B == b initial.")
    else:
        diff = np.abs(verificare_b.flatten() - b_initial.flatten())
        print(f"\n  [!] EROARE: diferente = {diff}")


# =============================================================================
#  PIVOTARE  —  Regula patrat (Gauss-Jordan)
# =============================================================================

def pivotare(A, m, n, i_piv, j_piv):
    """
    Regula patrat: transforma tabelul simplex prin Gauss-Jordan.
        Rand_r_nou = Rand_r_vechi / a_{rp}
        Rand_i_nou = Rand_i_vechi - a_{ip} * Rand_r_nou   (i != r)
    """
    A_np  = np.array(A, dtype=float)
    piv   = A_np[i_piv, j_piv]
    A_nou = np.zeros((m, n))

    A_nou[i_piv, :] = A_np[i_piv, :] / piv
    for i in range(m):
        if i != i_piv:
            A_nou[i, :] = A_np[i, :] - A_np[i, j_piv] * A_nou[i_piv, :]

    return A_nou.tolist()


# =============================================================================
#  ALGORITM SIMPLEX PRIMAL  —  bucla principala a PAS 3
# =============================================================================

def _afisare_solutie(indici_baza, b, n_orig, x_names, Z, nr_sol, optim, iteratie_stop):
    """Afiseaza solutia optima curenta (variabile + valoare Z)."""
    print(f"\n  Solutia {nr_sol} optima  "
          f"(I_{iteratie_stop} = I_STOP,  Z_{optim.upper()} = {fmt_frac(Z)}):")
    if n_orig is not None and x_names is not None:
        for i in range(n_orig):
            if i in indici_baza:
                pos = indici_baza.index(i)
                val = float(b[pos])
                print(f"        {x_names[i]} = {fmt_frac(val)}  [in baza]")
            else:
                print(f"        {x_names[i]} = 0.0   [secundara]")


def _gaseste_toate_coloanele_om(A, delta, indici_baza, n_orig=None):
    """
    Returneaza lista TUTUROR coloanelor ORIGINALE secundare cu Delta_j = 0
    si cel putin un element pozitiv in coloana (candidate pentru optim multiplu).

    Doar primele n_orig coloane sunt verificate — variabilele auxiliare
    (slack, surplus, artificiale) sunt excluse din detectia optimului multiplu.
    """
    epsilon = 1e-8
    candidate = []
    n_search = n_orig if n_orig is not None else A.shape[1]
    for j in range(n_search):
        if j not in indici_baza:
            if abs(delta[j]) < epsilon:
                if any(float(A[i, j]) > epsilon for i in range(A.shape[0])):
                    candidate.append(j)
    return candidate


def _exploreaza_ramura_om(A_stop, b_stop, c, indici_baza_stop, j_in,
                           nr_sol, iteratie_stop, optim,
                           x_names, n_orig, A_vechi_ext, b_initial,
                           coloane_intrate_prin_om, z_names=None):
    """
    -----------------------------------------------------------------------
    Exploreaza o ramura de optim multiplu pornind din tabelul I_STOP.

    Face O singura pivotare (coloana j_in intra in baza), obtine noul tabel,
    verifica daca TO = DA (I_{stop+1} = I_STOP pentru ramura),
    afiseaza solutia si proba.

    Parametri:
        A_stop, b_stop      — tabelul si termenii liberi la I_STOP
        indici_baza_stop    — baza la I_STOP
        j_in                — coloana care intra (candidata OM)
        nr_sol              — numarul solutiei ce urmeaza a fi afisata
        iteratie_stop       — indexul iteratiei I_STOP (pentru afisare)
        coloane_intrate_prin_om — set actualizat in-place cu j_in

    Returneaza (A_nou, b_nou, indici_baza_nou, cb_nou) dupa pivotare,
    sau (None,*) daca pivotarea nu e posibila.
    -----------------------------------------------------------------------
    """
    def fmt(mat):
        rows = []
        for row in mat:
            cells = "  ".join(f"{fmt_frac(x):>8}" for x in row)
            rows.append(f"[{cells}]")
        return "\n".join(rows)

    epsilon = 1e-8

    # C_up_B pentru ramura curenta
    i_out = criteriu_iesire_baza(A_stop, b_stop, j_in, indici_baza_stop, x_names=x_names, z_names=z_names)
    if i_out is None:
        print(f"  [!] Coloana x{j_in+1}: nu exista element pozitiv -> nu se poate pivota.")
        return None, None, None, None

    theta = fmt_frac(float(b_stop[i_out] / A_stop[i_out, j_in]))
    print(f"\n  C_down_B: intra  {x_names[j_in] if x_names else f'x{j_in+1}'}  (Delta_{j_in+1} = 0.0)")
    print(f"  C_up_B:   iese   a{indici_baza_stop[i_out]+1}  (Theta_min = {theta})")
    print(f"  Pivot a_{{r,p}} = a_{{{indici_baza_stop[i_out]+1},{j_in+1}}} = "
          f"{fmt_frac(float(A_stop[i_out, j_in]))}")

    # Pivotare Gauss-Jordan
    tabel     = np.hstack([A_stop, b_stop.reshape(-1, 1)])
    tabel_nou = np.array(pivotare(tabel.tolist(), *tabel.shape, i_out, j_in))
    A_nou     = tabel_nou[:, :-1]
    b_nou     = tabel_nou[:, -1]

    # Identificam noua baza si recalculam Delta pentru verificare TO
    try:
        indici_baza_nou = gaseste_indici_identitate(A_nou.tolist())
    except ValueError as e:
        print(f"  [!] Eroare identificare baza dupa pivotare OM: {e}")
        return None, None, None, None

    cb_nou  = np.array([c[idx] for idx in indici_baza_nou])
    zj_nou  = [float(np.dot(cb_nou, A_nou[:, j])) for j in range(A_nou.shape[1])]
    delta_nou = [float(c[j]) - zj_nou[j] for j in range(A_nou.shape[1])]
    Z_nou   = float(np.dot(cb_nou, b_nou))

    # Afisam tabelul ramurii
    print(f"\n{'='*60}")
    print(f"  ITERATIA RAMURA OM  (I_{iteratie_stop + 1})  —  Solutia {nr_sol}")
    print(f"{'='*60}")
    print("Tabelul simplex dupa pivotare OM:")
    print(fmt(A_nou))
    print(f"\nB (baza):    {[f'a{i+1}' for i in indici_baza_nou]}")
    xb_display = [f"a{indici_baza_nou[i]+1}={fmt_frac(float(b_nou[i]))}" for i in range(len(b_nou))]
    print(f"X_B:         {xb_display}")
    print(f"Delta_j:     [{chr(44).join(fmt_frac(d) for d in delta_nou)}]")
    print(f"Z^k:         {fmt_frac(Z_nou)}")

    # Verificam TO pentru noua ramura
    este_optim_nou = test_optimalitate(delta_nou, optim)
    if este_optim_nou:
        print(f"\n[V] TO(I_{iteratie_stop + 1}, {optim.upper()}) = DA  ->  "
              f"I_STOP = I_{iteratie_stop + 1}  ->  STOP ramura.")
    else:
        print(f"\n[!] TO = NU dupa pivotarea OM — solutia ramurii nu este optima.")

    # Afisam solutia ramurii
    _afisare_solutie(indici_baza_nou, b_nou, n_orig, x_names,
                     Z_nou, nr_sol, optim, iteratie_stop + 1)

    # Proba pentru aceasta ramura
    if A_vechi_ext is not None and b_initial is not None:
        afisare_proba(A_vechi_ext, indici_baza_nou, b_nou, b_initial, nr_sol)

    # Marcam coloana ca explorata
    coloane_intrate_prin_om.add(j_in)

    return A_nou, b_nou, indici_baza_nou, cb_nou


def simplex_primal(A_start, b_start, c_obiectiv, optim, x_names=None, n_orig=None,
                   A_vechi_ext=None, b_initial=None, z_names=None, exploreaza_om=True, prefer_indice_maxim=False):
    """
    -----------------------------------------------------------------------
    PAS 3 — ASP: Algoritmul Simplex Primal (iteratii I_0, I_1, I_2, ...)
    -----------------------------------------------------------------------
    La I_STOP, daca exista optim multiplu:
        - Se identifica TOATE coloanele j secundare cu Delta_j = 0
        - Pentru FIECARE astfel de coloana se face o pivotare independenta
          pornind DIN ACELASI tabel I_STOP  (nu in lant)
        - Fiecare ramura genereaza o solutie separata cu proba ei
        - Anti-ciclare: o coloana intrata deja prin OM nu mai este refolosita

    Returneaza (A_fin, b_fin, indici_baza, cb_fin) — solutia principala S1,
    sau (None, None, None, None) daca problema nu are solutie finita.
    -----------------------------------------------------------------------
    """
    A = A_start.copy().astype(float)
    b = b_start.copy().astype(float)
    c = np.array(c_obiectiv, dtype=float)

    iteratie         = 0
    MAX_ITERATII     = 1000

    def fmt(mat):
        rows = []
        for row in mat:
            cells = "  ".join(f"{fmt_frac(x):>8}" for x in row)
            rows.append(f"[{cells}]")
        return "\n".join(rows)

    # =========================================================================
    #  BUCLA PRINCIPALA
    # =========================================================================
    while iteratie < MAX_ITERATII:
        iteratie += 1

        # --- Identificam baza curenta si calculam C_B
        try:
            indici_baza = gaseste_indici_identitate(A.tolist())
        except ValueError as e:
            print(f"\n[!] Eroare la identificarea bazei: {e}")
            return None, None, None, None

        cb = np.array([c[idx] for idx in indici_baza])

        # --- Calculam z_j si Delta_j
        zj    = [float(np.dot(cb, A[:, j])) for j in range(A.shape[1])]
        delta = [float(c[j]) - zj[j]        for j in range(A.shape[1])]
        Z     = float(np.dot(cb, b))

        # --- Afisare tabel iteratie curenta
        print(f"\n{'='*60}")
        print(f"  ITERATIA {iteratie}  (I_{iteratie - 1})")
        print(f"{'='*60}")
        print("Tabelul simplex curent:")
        print(fmt(A))
        print(f"\nB (baza):    {[f'a{i+1}' for i in indici_baza]}")
        xb_display = [f"a{indici_baza[i]+1}={fmt_frac(float(b[i]))}" for i in range(len(b))]
        print(f"X_B:         {xb_display}")
        print(f"Delta_j:     [{chr(44).join(fmt_frac(d) for d in delta)}]")
        print(f"Z^k:         {fmt_frac(Z)}")
        print(f"{'='*60}")

        # --- Verificare Optim Infinit
        infinit, idx_k = verificare_optim_infinit(A, delta, optim)
        if infinit:
            print(f"\n[!] OPTIM INFINIT: coloana x{idx_k+1} are Delta favorabil "
                  f"dar toata coloana <= 0  ->  Z -> infinit.")
            return None, None, None, None

        # --- Test Optimalitate
        este_optim = test_optimalitate(delta, optim)

        if este_optim:
            # -----------------------------------------------------------------
            # I_STOP gasit — verificam mai intai daca exista variabile artificiale
            # in baza cu valoare != 0  =>  problema INCOMPATIBILA (nu are solutie)
            # -----------------------------------------------------------------
            if z_names and x_names:
                epsilon_z = 1e-6
                for zi, idx_baza_pos in enumerate(indici_baza):
                    var_name = x_names[idx_baza_pos] if idx_baza_pos < len(x_names) else None
                    if var_name in z_names:
                        val_z = float(b[zi])
                        if abs(val_z) > epsilon_z:
                            print(f"\n[!] PROBLEMA INCOMPATIBILA (NU ARE SOLUTIE):")
                            print(f"    La I_STOP = I_{iteratie-1}, variabila artificiala "
                                  f"{var_name} este in baza cu valoarea {fmt_frac(val_z)} != 0.")
                            print(f"    Conform metodei Big-M: daca la STOP exista z_i != 0 "
                                  f"in baza => sistemul de restrictii este incompatibil.")
                            return None, None, None, None

            # -----------------------------------------------------------------
            # I_STOP gasit — afisam S1 (solutia principala)
            # -----------------------------------------------------------------
            print(f"\n[V] TO(I_{iteratie-1}, {optim.upper()}) = DA  ->  "
                  f"I_STOP = I_{iteratie-1}  ->  STOP.")

            _afisare_solutie(indici_baza, b, n_orig, x_names, Z, 1, optim, iteratie - 1)

            if A_vechi_ext is not None and b_initial is not None:
                afisare_proba(A_vechi_ext, indici_baza, b, b_initial, 1)

            # -----------------------------------------------------------------
            # Verificam OPTIM MULTIPLU:
            # Gasim TOATE coloanele secundare cu Delta_j = 0
            # -----------------------------------------------------------------
            candidate_om = _gaseste_toate_coloanele_om(A, delta, indici_baza, n_orig=n_orig)

            if candidate_om and exploreaza_om:
                print(f"\n[OBS] OPTIM MULTIPLU: coloane secundare cu Delta=0: "
                      f"{[f'x{j+1}' for j in candidate_om]}")
                print(f"      Se vor explora {min(len(candidate_om), MAX_ITER_OPTIM_MULTIPLU)} "
                      f"ramuri (MAX_ITER_OPTIM_MULTIPLU = {MAX_ITER_OPTIM_MULTIPLU}).")

                # Salvam tabelul I_STOP pentru a porni fiecare ramura din el
                A_stop          = A.copy()
                b_stop          = b.copy()
                indici_baza_stop = list(indici_baza)
                coloane_intrate_prin_om = set()

                nr_sol = 2   # S1 deja afisata, urmatoarea e S2
                for j_in in candidate_om:
                    if nr_sol - 1 > MAX_ITER_OPTIM_MULTIPLU:
                        print(f"\n[OBS] Limita MAX_ITER_OPTIM_MULTIPLU = "
                              f"{MAX_ITER_OPTIM_MULTIPLU} atinsa. "
                              f"Ramurile ramase nu sunt explorate.")
                        break

                    # Verificare anti-ciclare: coloana deja intrata prin OM?
                    if j_in in coloane_intrate_prin_om:
                        print(f"\n  [ANTI-CICLARE] x{j_in+1} a mai fost introdusa "
                              f"prin OM -> ramura ignorata.")
                        continue

                    print(f"\n{'='*60}")
                    print(f"  RAMURA OM {nr_sol - 1}: x{j_in+1} intra in baza din I_{iteratie-1}")
                    print(f"{'='*60}")

                    _exploreaza_ramura_om(
                        A_stop, b_stop, c, indici_baza_stop, j_in,
                        nr_sol, iteratie - 1, optim,
                        x_names, n_orig, A_vechi_ext, b_initial,
                        coloane_intrate_prin_om, z_names=z_names
                    )
                    nr_sol += 1

            # Returnam intotdeauna S1 (solutia principala de la I_STOP)
            return A, b, indici_baza, cb

        else:
            # TO = NU -> C_down_B: alegem coloana p care intra in baza
            j_in = criteriu_intrare_baza(delta, c, optim, A=A, b=b)

        # --- C_up_B
        i_out = criteriu_iesire_baza(A, b, j_in, indici_baza, x_names=x_names, z_names=z_names, prefer_indice_maxim=prefer_indice_maxim)
        if i_out is None:
            print("[!] Coloana pivot nu are elemente pozitive  ->  Optim Infinit.")
            return None, None, None, None

        theta_min_val = float(b[i_out] / A[i_out, j_in])

        print(f"\n  C_down_B: intra  {x_names[j_in] if x_names else f'x{j_in+1}'}  "
              f"(Delta_{j_in+1} = {fmt_frac(delta[j_in])})")
        print(f"  C_up_B:   iese   a{indici_baza[i_out]+1}  "
              f"(Theta_min = {fmt_frac(theta_min_val)})")
        print(f"  Pivot a_{{r,p}} = a_{{{indici_baza[i_out]+1},{j_in+1}}} = "
              f"{fmt_frac(float(A[i_out, j_in]))}")

        # --- Pivotare Gauss-Jordan
        tabel     = np.hstack([A, b.reshape(-1, 1)])
        tabel_nou = np.array(pivotare(tabel.tolist(), *tabel.shape, i_out, j_in))
        A, b      = tabel_nou[:, :-1], tabel_nou[:, -1]

    print(f"\n[!] Limita {MAX_ITERATII} iteratii atinsa fara convergenta.")
    return None, None, None, None


# =============================================================================
#  PARSARE INPUT  —  PAS 1: Construirea PLS
# =============================================================================

def parsare_conditie_1(s):
    """
    PAS 1 — Conditia (1): Functia obiectiv.
    Citeste: 'max/min f(x) = c1*x1 + c2*x2 + ...'
    Returneaza: (optim, n, x, c)
    """
    s = s.strip()
    m = re.match(r'^(max|min)', s, re.IGNORECASE)
    if not m:
        raise ValueError("Nu s-a gasit 'max' sau 'min'")
    optim = m.group(1).lower()

    expr_m = re.search(r'=(.*)', s)
    if not expr_m:
        raise ValueError("Nu exista '=' in expresie")
    expr = expr_m.group(1)

    pattern = r'([+-]?\s*\d*\.?\d*)\s*\*?\s*[xX](\d+)'
    c, x = [], []
    for coef_str, var_index in re.findall(pattern, expr):
        coef_str = coef_str.replace(" ", "")
        if coef_str in ["", "+"]:
            coef = 1.0
        elif coef_str == "-":
            coef = -1.0
        else:
            coef = float(coef_str)
        c.append(coef)
        x.append(f"x{var_index}")

    return optim, len(x), x, c


def parsare_conditie_2(x_asteptat, optim, c_asteptat):
    """
    PAS 1 — Conditia (2): Restrictiile in forma standard.
    Adauga variabile slack (y) si artificiale (z) conform Big-M.
    Returneaza toate structurile necesare algoritmului si probei.
    """
    M = M_MAX if optim == "max" else M_MIN

    m_rest = int(input("Numar de restrictii: "))
    print("Restrictii:")

    n          = len(x_asteptat)
    A_raw      = []
    b_list     = []
    semne_list = []

    for _ in range(m_rest):
        s = input().strip()
        match = re.search(r'(<=|>=|=)', s)
        if not match:
            raise ValueError(f"Nu exista semn valid in: {s}")
        semn = match.group(1)
        semne_list.append(semn)

        stanga, dreapta = re.split(r'(?:<=|>=|=)', s, maxsplit=1)
        b_val = float(dreapta.strip())
        b_list.append(b_val)

        coef_row = [0.0] * n
        pattern  = r'([+-]?\s*\d*\.?\d*)\s*\*?\s*[xX](\d+)'
        for coef_str, var_index in re.findall(pattern, stanga):
            var = f"x{var_index}"
            if var not in x_asteptat:
                raise ValueError(f"Variabila {var} nu apare in functia obiectiv!")
            coef_str = coef_str.replace(" ", "")
            if coef_str in ["", "+"]:
                coef = 1.0
            elif coef_str == "-":
                coef = -1.0
            else:
                coef = float(coef_str)
            coef_row[x_asteptat.index(var)] = coef
        A_raw.append(coef_row)

    # Versiunile originale (pentru proba)
    A_vechi     = np.array(A_raw, dtype=float)
    b           = np.array(b_list, dtype=float)
    semne_vechi = np.array(semne_list).reshape(-1, 1)
    x_vechi     = list(x_asteptat)
    c_vechi     = list(c_asteptat)

    # Forma extinsa
    A_ext = [row[:] for row in A_raw]
    x_nou = list(x_asteptat)
    c_nou = list(float(v) for v in c_asteptat)

    nr_x = n

    # Adaugam coloanele y (slack/surplus)
    y_cols, y_names, y_c = [], [], []
    for i, semn in enumerate(semne_list):
        if semn in ("<=", ">="):
            nr_x += 1
            col    = [0.0] * m_rest
            col[i] = 1.0 if semn == "<=" else -1.0
            y_cols.append(col)
            y_names.append(f"x{nr_x}")
            y_c.append(0.0)

    # Adaugam coloanele z (artificiale)
    # Pentru restrictii cu "=": verificam daca exista deja o coloana in A_vechi
    # care este vectorul unitar e_i pentru randul i — daca da, nu mai adaugam artificial.
    # Aceasta acopera cazul in care problema este deja in forma standard
    # (ex: x4, x5 sunt deja variabile de baza cu coloana identitate in A).
    epsilon = 1e-8

    def este_vector_unitar_pe_randul(A_mat, rand_idx):
        """Returneaza indicele coloanei din A_mat care este e_{rand_idx}, sau None."""
        m_r, n_c = A_mat.shape
        for j in range(n_c):
            col = A_mat[:, j]
            if (abs(col[rand_idx] - 1.0) < epsilon and
                    sum(1 for v in col if abs(v) > epsilon) == 1):
                return j
        return None

    z_cols, z_names, z_c = [], [], []
    for i, semn in enumerate(semne_list):
        if semn in (">=", "="):
            # Verificam daca randul i are deja o coloana identitate in A_vechi
            idx_baza_existent = este_vector_unitar_pe_randul(A_vechi, i)
            if semn == "=" and idx_baza_existent is not None:
                # Coloana existenta serveste drept baza -> nu adaugam artificial
                print(f"  [INFO] Restrictia {i+1} (=): coloana x{idx_baza_existent+1} "
                      f"este deja vector unitar e{i+1} -> nu se adauga variabila artificiala.")
                continue
            nr_x += 1
            col    = [0.0] * m_rest
            col[i] = 1.0
            z_cols.append(col)
            z_names.append(f"x{nr_x}")
            z_c.append(float(M))

    for col in y_cols + z_cols:
        for i in range(m_rest):
            A_ext[i].append(col[i])

    x_nou += y_names + z_names
    c_nou += y_c + z_c

    A_nou  = np.array(A_ext, dtype=float)
    semne  = np.array(["="] * m_rest).reshape(-1, 1)

    return (
        A_nou, b, semne,
        x_nou, c_nou,
        A_vechi, x_vechi, c_vechi, semne_vechi,
        z_names   # lista numelor variabilelor artificiale (pentru detectia incompatibilitatii)
    )


def parsare_conditie_3(x_asteptat):
    """
    PAS 1 — Conditia (3): Afiseaza conditiile de nenegativitate x_j >= 0.
    """
    for var in x_asteptat:
        print(f"  {var} >= 0")