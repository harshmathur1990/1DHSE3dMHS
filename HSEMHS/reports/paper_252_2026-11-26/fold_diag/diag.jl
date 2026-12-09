# Rerun cut5 with check_fields! instrumented: print every column that fails the fold check
using HSEMHS, MPI, LinearAlgebra, Printf
BLAS.set_num_threads(1)
HSEMHS.ensure_mpi()
@eval HSEMHS begin
    const _orig_check = check_fields!
    function check_fields!(ws::EmbeddedWorkspace, st)
        res = ws.res; nk, ny, nx = size(res.z); r = MPI.Comm_rank(ws.par.comm)
        for i in 1:nx, j in 1:ny
            bad = [k for k in 1:nk-1 if !(res.z[k+1, j, i] < res.z[k, j, i] && res.tau500[k+1, j, i] > res.tau500[k, j, i])]
            isempty(bad) && continue
            open("/mn/stornext/d9/data/harshm/HSEMHS/HSEMHS/out/fold_diag_2026-11-26/fold_rank$(r)_j$(j)_i$(i).txt", "w") do io
                println(io, "rank $r local (j,i) = ($j,$i) bad k = $bad cut_level = $(get(st.stats, "cut_level", -1))")
                println(io, "k logtau z_m dz_m lnP chi500 rho")
                for k in 1:nk
                    dz = k < nk ? res.z[k+1, j, i] - res.z[k, j, i] : NaN
                    @printf(io, "%d %.4f %.10e %.6e %.8f %.6e %.6e\n", k, res.logtau500[k, j, i], res.z[k, j, i], dz,
                            res.lnP[k, j, i], res.chi500[k, j, i], res.rho[k, j, i])
                end
            end
        end
        return Base.invokelatest(_orig_check, ws, st)
    end
end
code = HSEMHS.run_config(ARGS[1])
MPI.Finalized() || MPI.Finalize()
exit(code)
