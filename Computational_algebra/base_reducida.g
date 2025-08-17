miDivisionVVg := function(f, fs, R)
  local s, qs, r, p, i, step, lt_fi, lt_p, m, grlexord, vars, exponents_fi, exponents_p, is_divisible, quotient_exponents, j;

  s := Length(fs);
  qs := List([1..s], i -> Zero(R));  # Inicializa q1,...,qs a 0
  r := Zero(R);                      # Inicializa el resto r a 0
  p := f;
  grlexord := MonomialGrlexOrdering(); 
  vars := IndeterminatesOfPolynomialRing(R);  # Lista de variables [x, y, z]

  # Print("\n--- Inicio de la división ---\n");
  # Print("Dividendo inicial p: ", p, "\n\n");

  while p <> Zero(R) do
    # Print("\n--- Nueva iteración ---\n");
    # Print("p actual: ", p, "\n");
    i := 1;
    step := false;
    while i <= s and not step do
      lt_fi := LeadingMonomialOfPolynomial(fs[i], grlexord);
      lt_p := LeadingMonomialOfPolynomial(p, grlexord);
      lc_fi := LeadingCoefficientOfPolynomial(fs[i], grlexord);  # Coeficiente líder de fs[i]
      lc_p := LeadingCoefficientOfPolynomial(p, grlexord);       # Coeficiente líder de p
      # Print("\nIntentando dividir lt_p = ", lt_p, " entre lt_fi = ", lt_fi, "\n");

      # Verificar divisibilidad comparando exponentes
      exponents_fi := List(vars, var -> DegreeIndeterminate(lt_fi, var));
      exponents_p := List(vars, var -> DegreeIndeterminate(lt_p, var));
      is_divisible := ForAll([1..Length(vars)], j -> exponents_fi[j] <= exponents_p[j]);

      if is_divisible then
        quotient_exponents := exponents_p - exponents_fi;
        m := (lc_p / lc_fi) * Product([1..Length(vars)], j -> vars[j]^quotient_exponents[j]);
        # Print("División exitosa. Cociente parcial m = ", m, "\n");

        qs[i] := qs[i] + m;
        p := p - m * fs[i];
        step := true;
        # Print("Actualización: qs[", i, "] = ", qs[i], ", nuevo p = ", p, "\n");
      else
        # Print("No divisible. Probando siguiente divisor...\n");
        i := i + 1;
      fi;
    od;
    if not step then
      Print("Ningún divisor funcionó. Moviendo ", LeadingTermOfPolynomial(p, grlexord), " al resto.\n");
      r := r + LeadingTermOfPolynomial(p, grlexord);
      p := p - LeadingTermOfPolynomial(p, grlexord);
    fi;
  od;

  # Print("\n--- Resultado Final ---\n");
  # Print("Cocientes qs: ", qs, "\n");
  # Print("Resto r: ", r, "\n");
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

# Función corregida para convertir [índice, exponente] a polinomio
ConvertToPoly := function(lista, R)
    local result, term, i, mon, idx, exp;
    result := [];
    for term in lista do
        mon := One(R);  # identidad multiplicativa
        for i in [1,3..Length(term)-1] do
            idx := term[i];
            exp := term[i+1];
            mon := mon * R.(idx)^exp;
        od;
        Add(result, mon);
    od;
    return result;
end;


# Función para obtener términos de un polinomio como lista de monomios
TerminosPolinomio := function(p, R)
  local ext_rep, terminos_impares;
  
  if p = Zero(R) then
    return [];
  fi;
  
  ext_rep := ExtRepPolynomialRatFun(p);
  terminos_impares := [];
  
  # Extraer términos impares (exponentes)
  for i in [1, 3..Length(ext_rep)-1] do
    Add(terminos_impares, ext_rep[i]);
  od;
  
  # Convertir a monomios
  return ConvertToPoly(terminos_impares, R);
end;

miBuchberger := function(L, R)
  local G, Gprev, pares, f, g, s, resultado, r, i, j;

  G := ShallowCopy(L);  # Empezamos con G = L

  repeat
    Gprev := ShallowCopy(G);  # Guardamos copia para comparar después
    # Print("\nIteración de Buchberger: tamaño actual de G = ", Length(G), "\n");

    # Comparamos todos los pares (fi, fj) con i < j
    for i in [1..Length(Gprev)-1] do
      for j in [i+1..Length(Gprev)] do
        f := Gprev[i];
        g := Gprev[j];

        # Print("\nProcesando par (", i, ", ", j, "):\n");
        s := miSPolinomiog(f, g, R);
        # Print("S-polinomio = ", s, "\n");

        resultado := miDivisionVVg(s, Gprev, R);
        r := resultado[2];  # El resto

        if r <> Zero(R) then
          Add(G, r);
          # Print("Se añadió nuevo polinomio al conjunto G: ", r, "\n");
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

ReduccionFinal := function(G, R)
    local grlexord, i, p, otros, resto, newG, cambios;
    
    grlexord := MonomialGrlexOrdering();
    newG := ShallowCopy(G);
    cambios := true;
    
    Print("\n=== INICIO DE REDUCCIÓN FINAL ===\n");
    
    while cambios do
        cambios := false;
        Print("\n--- Iteración con ", Length(newG), " polinomios ---\n");
        Print("Estado actual: ", newG, "\n");
        
        i := 1;
        while i <= Length(newG) do
            p := newG[i];
            otros := Filtered(newG, q -> q <> p);
            
            Print("\nProcesando g", i, ": ", p);
            if Length(otros) > 0 then
                Print("\nReduciendo contra: ", otros);
                resto := miDivisionVVg(p, otros, R)[2];
                Print("\nResultado reducción: ", resto);
                
                if resto <> p then
                    if resto = Zero(R) then
                        Print("\nELIMINADO (se reduce a 0)");
                        Remove(newG, i);
                        cambios := true;
                        i := i - 1;  # Ajustar índice tras eliminación
                    else
                        Print("\nACTUALIZADO: ", p, " → ", resto);
                        newG[i] := resto;
                        cambios := true;
                    fi;
                fi;
            else
                Print(" (nada para reducir)");
            fi;
            i := i + 1;
        od;
    od;
    
    # Eliminar posibles duplicados
    newG := Set(newG);
    
    Print("\n\n=== RESULTADO FINAL ===\n");
    for i in [1..Length(newG)] do
        Print("g", i, " = ", newG[i], "\n");
    od;
    
    return newG;
end;

miGroebnerReducida := function(L, R)
    local G, Gred, i, p, terminos, term, otros, grlexord;
    
    # Paso 1: Calcular base de Gröbner
    Print("\n>>> Calculando base de Gröbner con Buchberger...");
    G := miBuchberger(L, R);
    Print("\nBase intermedia: ", G);
    
    # Paso 2: Normalización
    grlexord := MonomialGrlexOrdering();
    G := Filtered(G, p -> p <> Zero(R));
    G := List(G, p -> p / LeadingCoefficientOfPolynomial(p, grlexord));
    G := Set(G);
    Print("\n\n>>> Después de normalizar: ", G);
    
    # Paso 3: Eliminación redundante inicial
    Print("\n\n>>> Eliminando redundancias iniciales...");
    Gred := ShallowCopy(G);
    i := 1;
    while i <= Length(Gred) do
        p := Gred[i];
        otros := ShallowCopy(Gred);
        Remove(otros, i);
        
        terminos := TerminosPolinomio(p, R);
        if ForAny(terminos, t -> Length(otros) > 0 and miDivisionVVg(t, otros, R)[2] = Zero(R)) then
            Print("\nEliminando ", p, " porque tiene términos redundantes");
            Remove(Gred, i);
        else
            i := i + 1;
        fi;
    od;
    Print("\n\n>>> Después de eliminar redundancias: ", Gred);
    
    # Paso 4: Reducción final completa
    Print("\n\n>>> Aplicando reducción final...");
    Gred := ReduccionFinal(Gred, R);
    
    return Gred;
end;





### Ejercicio 9

R := PolynomialRing(Rationals, ["x", "y", "z", "t"]);
x := R.1; y := R.2; z := R.3;t := R.4;

f := 3 * x - 6 * y - 2 * z;
g := 2 * x - 4 * y + 4 * t;
h := x - 2 * y - z - t ;

# Conjunto inicial de polinomios
L := [f, g, h];


# Obtener la base reducida
G := miGroebnerReducida(L, R);


# Calcular la base de Gröbner Reducida
rgb := ReducedGroebnerBasis(L, MonomialGrlexOrdering());

# Imprimir resultado
Print("\n--- Base de Gröbner Reducida calculada por GroebnerBasis ---\n");
for i in [1..Length(rgb)] do
  Print("g", i, " = ", rgb[i], "\n");
od;
