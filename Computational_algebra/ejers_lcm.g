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

miSPolinomio := function(f, g, R)
    local grlexord, lt_f, lt_g, lc_f, lc_g, alpha, beta, gamma, term1, term2, mon1, mon2;

    # Usar orden grlex
    lexord := MonomialLexOrdering();

    # Obtener término y coeficiente líder con orden dado
    lt_f := LeadingMonomialOfPolynomial(f, lexord);
    lt_g := LeadingMonomialOfPolynomial(g, lexord);
    lc_f := LeadingCoefficientOfPolynomial(f, lexord);
    lc_g := LeadingCoefficientOfPolynomial(g, lexord);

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

miSPolinomioi := function(f, g, R)
    local grlexord, lt_f, lt_g, lc_f, lc_g, alpha, beta, gamma, term1, term2, mon1, mon2;

    # Usar orden grlex
    degrevlexord := MonomialGrevlexOrdering();

    # Obtener término y coeficiente líder con orden dado
    lt_f := LeadingMonomialOfPolynomial(f, degrevlexord);
    lt_g := LeadingMonomialOfPolynomial(g, degrevlexord);
    lc_f := LeadingCoefficientOfPolynomial(f, degrevlexord);
    lc_g := LeadingCoefficientOfPolynomial(g, degrevlexord);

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


### Ejercicio 2

# a
R := PolynomialRing(Rationals, ["x", "y", "z"]);
x := R.1; y := R.2; z := R.3;

f := 4 * x^2 * z - 7 * y^2;
g := x * y * z^2 + 3 * x * z^4;


s := miSPolinomio(f, g, R);
sg := miSPolinomiog(f, g, R);
si := miSPolinomioi(f, g, R);
Print("En el apartado a, el S-polinomio lex de f y g es:\n", s, "\n");
Print("En el apartado a, el S-polinomio grad de f y g es:\n", sg, "\n");
Print("En el apartado a, el S-polinomio inv de f y g es:\n", si, "\n");

# b
R := PolynomialRing(Rationals, ["x", "y", "z"]);
x := R.1; y := R.2; z := R.3;

f := x^4 * y - z^2;
g := 3 * x * z^2 - y;


s := miSPolinomio(f, g, R);
sg := miSPolinomiog(f, g, R);
si := miSPolinomioi(f, g, R);
Print("En el apartado b, el S-polinomio lex de f y g es:\n", s, "\n");
Print("En el apartado b, el S-polinomio grad de f y g es:\n", sg, "\n");
Print("En el apartado b, el S-polinomio inv de f y g es:\n", si, "\n");

# c
Qi := GaussianRationals;
R := PolynomialRing(Qi, ["x", "y", "z"]);
x := R.1; y := R.2; z := R.3;

f := x^7 * y^2 * z + 2 * E(4) * x * y * z;
g := 2 * x^7 * y^2 * z + 4;


s := miSPolinomio(f, g, R);
sg := miSPolinomiog(f, g, R);
si := miSPolinomioi(f, g, R);
Print("En el apartado c, el S-polinomio lex de f y g es:\n", s, "\n");
Print("En el apartado c, el S-polinomio grad de f y g es:\n", sg, "\n");
Print("En el apartado c, el S-polinomio inv de f y g es:\n", si, "\n");

### Ejercicio 3

# Efectivamente S(f,g) depende del orden elegido. Se puede ver que en el caso del
# lexicográfico el LC varía en el apartado a, mientras que en el b y c coincide con los
# otros órdenes. Por este motivo se produce una variación del resultado de a, pero no de b y c.



