miDivisionVVg := function(f, fs, R)
  local s, qs, r, p, i, step, lt_fi, lt_p, m, grlexord, vars, exponents_fi, exponents_p, is_divisible, quotient_exponents, j;

  s := Length(fs);
  qs := List([1..s], i -> Zero(R));  # Inicializa q1,...,qs a 0
  r := Zero(R);                      # Inicializa el resto r a 0
  p := f;
  grlexord := MonomialGrlexOrdering(); 
  vars := IndeterminatesOfPolynomialRing(R);  # Lista de variables [x, y, z]

  Print("\n--- Inicio de la división ---\n");
  Print("Dividendo inicial p: ", p, "\n\n");

  while p <> Zero(R) do
    Print("\n--- Nueva iteración ---\n");
    Print("p actual: ", p, "\n");
    i := 1;
    step := false;
    while i <= s and not step do
      lt_fi := LeadingMonomialOfPolynomial(fs[i], grlexord);
      lt_p := LeadingMonomialOfPolynomial(p, grlexord);
      lc_fi := LeadingCoefficientOfPolynomial(fs[i], grlexord);  # Coeficiente líder de fs[i]
      lc_p := LeadingCoefficientOfPolynomial(p, grlexord);       # Coeficiente líder de p
      Print("\nIntentando dividir lt_p = ", lt_p, " entre lt_fi = ", lt_fi, "\n");

      # Verificar divisibilidad comparando exponentes
      exponents_fi := List(vars, var -> DegreeIndeterminate(lt_fi, var));
      exponents_p := List(vars, var -> DegreeIndeterminate(lt_p, var));
      is_divisible := ForAll([1..Length(vars)], j -> exponents_fi[j] <= exponents_p[j]);

      if is_divisible then
        quotient_exponents := exponents_p - exponents_fi;
        m := (lc_p / lc_fi) * Product([1..Length(vars)], j -> vars[j]^quotient_exponents[j]);
        Print("División exitosa. Cociente parcial m = ", m, "\n");

        qs[i] := qs[i] + m;
        p := p - m * fs[i];
        step := true;
        Print("Actualización: qs[", i, "] = ", qs[i], ", nuevo p = ", p, "\n");
      else
        Print("No divisible. Probando siguiente divisor...\n");
        i := i + 1;
      fi;
    od;
    if not step then
      Print("Ningún divisor funcionó. Moviendo ", LeadingTermOfPolynomial(p, grlexord), " al resto.\n");
      r := r + LeadingTermOfPolynomial(p, grlexord);
      p := p - LeadingTermOfPolynomial(p, grlexord);
    fi;
  od;

  Print("\n--- Resultado Final ---\n");
  Print("Cocientes qs: ", qs, "\n");
  Print("Resto r: ", r, "\n");
  return [qs, r];
end;


miExponente := function(p)
    local exps, i, pos, termino;

    termino := ExtRepPolynomialRatFun(p)[1];

    # Inicializa todos los exponentes con 0 para las num_vars variables
    exps := List([1..3], x -> 0); 

                

    # Iteramos sobre la lista de términos de la forma [pos1, exp1, pos2, exp2, ...]
    i := 1;
    while i <= Length(termino) do
        pos := termino[i];  # Obtener la posición de la variable
        if pos <= 3 then
            exps[pos] := termino[i+1];  # Asignar el exponente correspondiente a esa posición
        fi;
        i := i + 2;  # Avanzamos de dos en dos (pos, exp)
    od;

    return exps;
end;

miLCM := function(alpha, beta)
    # Verificamos que las listas tengan la misma longitud
    if Length(alpha) <> Length(beta) then
        Error("Las listas alpha y beta deben tener la misma longitud");
    fi;
    
    # Comparamos término a término y nos quedamos con el mayor
    return List([1..Length(alpha)], i -> Maximum(alpha[i], beta[i]));
end;

miSPolinomiog := function(f, g, R)
    local grlexord, lt_f, lt_g, lc_f, lc_g, alpha, beta, gamma, term1, term2, mon1, mon2;

    # Usar orden grlex
    grlexord := MonomialGrlexOrdering();

    # Obtener término y coeficiente líder con orden dado
    lt_f := LeadingMonomialOfPolynomial(f, grlexord);
    lt_g := LeadingMonomialOfPolynomial(g, grlexord);
    lc_f := LeadingCoefficientOfPolynomial(f, grlexord);
    lc_g := LeadingCoefficientOfPolynomial(g, grlexord);

    # Obtener exponentes de los términos líderes usando miExponente
    alpha := miExponente(lt_f);
    beta := miExponente(lt_g);

    # Calcular mínimo común múltiplo de los exponentes
    gamma := miLCM(alpha, beta);

    # Construir monomios multiplicadores: X^{gamma - alpha} y X^{gamma - beta}
    mon1 := Product([1..Length(alpha)], i -> IndeterminatesOfPolynomialRing(R)[i]^(gamma[i] - alpha[i]));
    mon2 := Product([1..Length(beta)], i -> IndeterminatesOfPolynomialRing(R)[i]^(gamma[i] - beta[i]));

    # Construir los términos: term1 = lc_g * mon1 * f, term2 = lc_f * mon2 * g
    term1 := lc_g * mon1 * f;
    term2 := lc_f * mon2 * g;

    # Devolver S-polinomio
    return term1 - term2;
end;

miBuchberger := function(L, R)
  local G, Gprev, pares, f, g, s, resultado, r, i, j;

  G := ShallowCopy(L);  # Empezamos con G = L

  repeat
    Gprev := ShallowCopy(G);  # Guardamos copia para comparar después
    Print("\nIteración de Buchberger: tamaño actual de G = ", Length(G), "\n");

    # Comparamos todos los pares (fi, fj) con i < j
    for i in [1..Length(Gprev)-1] do
      for j in [i+1..Length(Gprev)] do
        f := Gprev[i];
        g := Gprev[j];

        Print("\nProcesando par (", i, ", ", j, "):\n");
        s := miSPolinomiog(f, g, R);
        Print("S-polinomio = ", s, "\n");

        resultado := miDivisionVVg(s, Gprev, R);
        r := resultado[2];  # El resto

        if r <> Zero(R) then
          Add(G, r);
          Print("Se añadió nuevo polinomio al conjunto G: ", r, "\n");
        else
          Print("El resto es 0, no se añade nada.\n");
        fi;
      od;
    od;
  until Length(G) = Length(Gprev);

  Print("\n--- Base de Gröbner Final ---\n");
  for i in [1..Length(G)] do
    Print("g", i, " = ", G[i], "\n");
  od;

  return G;
end;

### Ejercicio 6

# a
# R := PolynomialRing(Rationals, ["x", "y", "z"]);
# x := R.1; y := R.2; z := R.3;

# f := x^4 * y^2 - z;
# g := x^3 * y^3 - 1;
# h := x^2 * y^4 - 2 * z;

# # Conjunto inicial de polinomios
# L := [f, g, h];

# # Llamada al algoritmo de Buchberger
# G := miBuchberger(L, R);

# b
# F2 := GF(2);
# R := PolynomialRing(F2, ["x", "y", "z"]);
# x := R.1; y := R.2; z := R.3;

# f := x^4 * y^2 - z;
# g := x^3 * y^3 - 1;
# h := x^2 * y^4 - 2 * z;

# # Conjunto inicial de polinomios
# L := [f, g, h];

# # Llamada al algoritmo de Buchberger
# G := miBuchberger(L, R);

# c
# F3 := GF(3);
# R := PolynomialRing(F3, ["x", "y", "z"]);
# x := R.1; y := R.2; z := R.3;

# f := x^4 * y^2 - z;
# g := x^3 * y^3 - 1;
# h := x^2 * y^4 - 2 * z;

# # Conjunto inicial de polinomios
# L := [f, g, h];

# # Llamada al algoritmo de Buchberger
# G := miBuchberger(L, R);

# d
# F4 := GF(4);
# R := PolynomialRing(F4, ["x", "y", "z"]);
# x := R.1; y := R.2; z := R.3;

# f := x^4 * y^2 - z;
# g := x^3 * y^3 - 1;
# h := x^2 * y^4 - 2 * z;

# # Conjunto inicial de polinomios
# L := [f, g, h];

# # Llamada al algoritmo de Buchberger
# G := miBuchberger(L, R);

# e
# F5 := GF(5);
# R := PolynomialRing(F5, ["x", "y", "z"]);
# x := R.1; y := R.2; z := R.3;

# f := x^4 * y^2 - z;
# g := x^3 * y^3 - 1;
# h := x^2 * y^4 - 2 * z;

# # Conjunto inicial de polinomios
# L := [f, g, h];

# # Llamada al algoritmo de Buchberger
# G := miBuchberger(L, R);

### Ejercicio 7

# a
# R := PolynomialRing(Rationals, ["x", "y", "z"]);
# x := R.1; y := R.2; z := R.3;

# f := x^2 * y - 1;
# g := x * y^2 - x;

# # Conjunto inicial de polinomios
# L := [f, g];

# # Llamada al algoritmo de Buchberger
# G := miBuchberger(L, R);

# # Calcular la base de Gröbner
# gb := GroebnerBasis(L, MonomialGrlexOrdering());

# # Imprimir resultado
# Print("\n--- Base de Gröbner calculada por GroebnerBasis ---\n");
# for i in [1..Length(gb)] do
#   Print("g", i, " = ", gb[i], "\n");
# od;

# Me da la misma base pero con un polinomio extra.

# b
# R := PolynomialRing(Rationals, ["x", "y", "z"]);
# x := R.1; y := R.2; z := R.3;

# f := x^2 + y;
# g := x^4 + 2 * x^2 * y + y^2 + 3;

# # Conjunto inicial de polinomios
# L := [f, g];

# # Llamada al algoritmo de Buchberger
# G := miBuchberger(L, R);

# # Calcular la base de Gröbner
# gb := GroebnerBasis(L, MonomialGrlexOrdering());

# # Imprimir resultado
# Print("\n--- Base de Gröbner calculada por GroebnerBasis ---\n");
# for i in [1..Length(gb)] do
#   Print("g", i, " = ", gb[i], "\n");
# od;

# Da la misma base cambiando el signo de un polinomio

# c
R := PolynomialRing(Rationals, ["x", "y", "z"]);
x := R.1; y := R.2; z := R.3;

f := x - z^4;
g := y - z^5;

# Conjunto inicial de polinomios
L := [f, g];

# Llamada al algoritmo de Buchberger
G := miBuchberger(L, R);

# Calcular la base de Gröbner
gb := GroebnerBasis(L, MonomialGrlexOrdering());

# Imprimir resultado
Print("\n--- Base de Gröbner calculada por GroebnerBasis ---\n");
for i in [1..Length(gb)] do
  Print("g", i, " = ", gb[i], "\n");
od;

# Una vez más es la misma base cambiando un signo


