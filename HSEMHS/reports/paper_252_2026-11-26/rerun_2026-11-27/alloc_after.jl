# Run the testsets of test_embedded.jl whose names start with ARGS (in file order), then the allocation testset with
# its volumes printed: which earlier testset makes column_hse_z allocate more?
using Test, HSEMHS, MPI, HDF5, LinearAlgebra
const H = HSEMHS
BLAS.set_num_threads(1)
H.ensure_mpi()
cd(joinpath(pkgdir(HSEMHS), "test"))
include(joinpath(pkgdir(HSEMHS), "test", "embedded_helpers.jl"))
comm = MPI.COMM_WORLD
tab = H.load_table(ETABLE)
blas0 = BLAS.get_num_threads()
src = read(joinpath(pkgdir(HSEMHS), "test", "test_embedded.jl"), String)
function block(name)
    i0 = findfirst("    @testset \"" * name, src)[1]
    i1 = findnext("\n    end\n", src, i0)[end]
    src[i0:i1]
end
alloc = replace(block("allocations per warmed-up solve"), "@test c <= budgets[mode]" => "println(\"VOL \", mode, \" \", round(c; digits = 1), \" budget \", budgets[mode])")
@testset "pre" begin
    for a in ARGS
        println("PRE ", a); include_string(Main, block(a))
    end
    include_string(Main, alloc)
end
