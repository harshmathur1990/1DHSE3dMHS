# The field in the observer's frame (B_los, B_perp, B_azimuth): the rotation to the local frame and its inverse, and the
# τ-grid file input, which must give the same atmosphere as the same field given as B_x, B_y, B_z.

@isdefined(ETABLE) || include("embedded_helpers.jl")

@testset "line-of-sight field" begin
    @testset "rotation" begin
        # μ = 1: the image of +x is +x, Blos is Bz
        bx, by, bz = H.los_to_local(3.0, 2.0, π / 6, 1.0, 40.0)
        @test (bx, by, bz) == (2cos(π / 6), 2sin(π / 6), 3.0)
        # μ = 0.5, φ = 0: a vertical field leans away from the tilt on the sky (χ = π)
        lo, pe, ch = H.local_to_los(0.0, 0.0, 1.0, 0.5, 0.0)
        @test lo ≈ 0.5 && pe ≈ sqrt(0.75) && abs(ch) ≈ π
        # μ = 0.5, φ = 0: a horizontal field along +x (toward the tilt) points along the image of +x (χ = 0), and is
        # seen partly along the line of sight; with φ = 90° the tilt is along +y and +x is transverse
        lo, pe, ch = H.local_to_los(1.0, 0.0, 0.0, 0.5, 0.0)
        @test lo ≈ sqrt(0.75) && pe ≈ 0.5 && abs(ch) < 1e-12
        lo, pe, ch = H.local_to_los(1.0, 0.0, 0.0, 0.5, 90.0)
        @test abs(lo) < 1e-12 && pe ≈ 1 && abs(ch) < 1e-12
        # a field along the line of sight is Blos only, at any view
        for (mu, phi) in ((0.3, 0.0), (0.7, 30.0), (0.9, -120.0))
            n, e1, e2 = H.sky_basis(mu, phi)
            lo, pe, _ = H.local_to_los(n..., mu, phi)
            @test lo ≈ 1 && abs(pe) < 1e-12
            @test sum(n .* e1) ≈ 0 atol = 1e-15
            @test sum(e1 .* e2) ≈ 0 atol = 1e-15
        end
        # round trip and |B| on random fields
        B = (randn(7, 5), randn(7, 5), randn(7, 5))
        for (mu, phi) in ((1.0, 0.0), (0.5, 0.0), (0.3, 77.0))
            lo, pe, ch = H.local_to_los(B..., mu, phi)
            @test all(pe .>= 0)
            @test lo .^ 2 .+ pe .^ 2 ≈ B[1] .^ 2 .+ B[2] .^ 2 .+ B[3] .^ 2
            @test all(H.los_to_local(lo, pe, ch, mu, phi) .≈ B)
        end
        @test_throws H.InvalidInput H.sky_basis(0.0, 0.0)
    end

    @testset "file input (μ $mu, φ $phi)" for (mu, phi) in ((1.0, 0.0), (0.7, 30.0))
        fx = load_tau_fixture("11x12", Colon())
        lo, pe, ch = H.local_to_los(fx.Bx, fx.By, fx.Bz, mu, phi)
        mktempdir() do d
            function inp(name; los)
                p = joinpath(d, name)
                h5open(p, "w") do f
                    f["log10tau500"] = fx.lt; f["x"] = fx.x; f["y"] = fx.y
                    f["temperature"] = exp.(fx.lnT)
                    if los
                        f["B_los"] = lo .* 1e4; attributes(f["B_los"])["units"] = "G"      # gauss is converted
                        f["B_perp"] = pe
                        f["B_azimuth"] = rad2deg.(ch); attributes(f["B_azimuth"])["units"] = "deg"
                    else
                        f["B_x"] = fx.Bx; f["B_y"] = fx.By; f["B_z"] = fx.Bz
                    end
                end
                return p
            end
            function run(p, out)
                c = joinpath(d, "c.toml")
                write(c, """
                    [run]
                    mode = "column-hse-ltau"
                    output = "$out"
                    overwrite = true
                    [input]
                    file = "$p"
                    [physics]
                    g = 274.0
                    [eos]
                    table_file = "$ETABLE"
                    [view]
                    mu = $mu
                    azimuth_deg = $phi
                    geometry = "inclined"
                    """)
                return cd(() -> H.run_config(c), joinpath(@__DIR__, ".."))
            end
            a, b = joinpath(d, "local.h5"), joinpath(d, "los.h5")
            @test run(inp("local.nc"; los = false), a) == 0
            @test run(inp("los.nc"; los = true), b) == 0
            h5open(a, "r") do fa
                h5open(b, "r") do fb
                    @test read(attributes(fa)["field_input"]) == "local"
                    @test read(attributes(fb)["field_input"]) == "los"
                    for nm in ("Bx", "By", "Bz", "Pgas", "z_m")
                        @test read(fb["tau_grid/$nm"]) ≈ read(fa["tau_grid/$nm"]) rtol = 1e-10
                    end
                    # the field given in the observer's frame comes back in it (Julia reads the output (x, y, τ))
                    rd(nm) = permutedims(read(fb["tau_grid/$nm"]), (3, 2, 1))
                    @test !haskey(fa, "tau_grid/B_los")
                    @test rd("B_los") ≈ lo atol = 1e-12
                    @test rd("B_perp") ≈ pe atol = 1e-12
                    d = rd("B_azimuth_deg") .- rad2deg.(ch)
                    @test maximum(abs.(mod.(d .+ 180, 360) .- 180)[pe .> 1e-9]) < 1e-8
                end
            end
        end
    end

    @testset "invalid field datasets" begin
        fx = load_tau_fixture("11x12", Colon())
        mktempdir() do d
            function rc(write_field)
                p = joinpath(d, "in.nc"); out = joinpath(d, "out.h5"); c = joinpath(d, "c.toml")
                h5open(p, "w") do f
                    f["log10tau500"] = fx.lt; f["x"] = fx.x; f["y"] = fx.y
                    f["temperature"] = exp.(fx.lnT)
                    write_field(f)
                end
                write(c, "[run]\nmode = \"column-hse-ltau\"\noutput = \"$out\"\noverwrite = true\n[input]\nfile = \"$p\"\n" *
                         "[physics]\ng = 274.0\n[eos]\ntable_file = \"$ETABLE\"\n")
                return cd(() -> H.run_config(c), joinpath(@__DIR__, ".."))
            end
            z = zero(fx.Bx)
            los!(f; units = "deg", perp = z) = (f["B_los"] = z; f["B_perp"] = perp; f["B_azimuth"] = z;
                                                units === nothing || (attributes(f["B_azimuth"])["units"] = units))
            @test rc(f -> (los!(f); f["B_x"] = z; f["B_y"] = z; f["B_z"] = z)) == 4     # both frames
            @test rc(f -> los!(f; units = nothing)) == 4                                 # azimuth without units
            @test rc(f -> los!(f; units = "arcsec")) == 4                                # unknown angle unit
            @test rc(f -> los!(f; perp = z .- 1)) == 4                                   # negative B_perp
            @test rc(f -> (f["B_los"] = z; f["B_perp"] = z)) == 4                        # incomplete
            @test rc(f -> nothing) == 4                                                  # no field
            @test rc(f -> los!(f)) == 0
        end
    end
end
