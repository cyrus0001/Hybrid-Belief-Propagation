import sys
import multiprocessing
from importlib import import_module
from datetime import datetime
import time 

from python.inequalities import (
    extract_inequality_coefficients,
    get_ineqsign,
    Inequality,
)
import python.version as version
from python.propagation_data import (
    LWEInstance,
    PropagationData,
    PropagationDataStep,
)
from python.solve import solve
from python.helpers import (
    flatten_key,
    check_inequalities,
    bino,
    IneqType,
    print_v,
)

check_bp = import_module(f"check_bp{version.KYBER_VERSION}")
python_kyber = import_module(f"python_kyber{version.KYBER_VERSION}")

verbose = True
USE_HYBRID = True
GROUP_SIZE = 64 

def propagate(
    key,
    graph,
    count_steps=1,
    step_size=1,
    thread_count=None,
    propagation_data=None,
):
    if thread_count is None:
        thread_count = multiprocessing.cpu_count()

    success = False

    # Same as SBP code
    step_size *= 2

    bp_start = time.perf_counter()

    results_list = graph.get_results(thread_count)
    step_data = PropagationDataStep.new(results_list, key, 0)

    if propagation_data:
        propagation_data.add_step(0, step_data)
        propagation_data.set_start(datetime.now())

    print_v(f"Using {thread_count} threads.")
    print_v(f"USE_HYBRID={USE_HYBRID}, GROUP_SIZE={GROUP_SIZE}\n")

    best_correct = step_data.correct_coefficients
    stagnation_counter = 0

    for step in range(0, 2 * count_steps, step_size):
        step_id = step // 2

        if propagation_data:
            propagation_data.start_step_timer(step_id)

        step_start = time.perf_counter()

        if USE_HYBRID:
            print_v(f"\n---- HBP propagation step {step_id} ----")
            graph.propagate_grouped_hybrid(
                step_size,
                GROUP_SIZE,
                thread_count,
            )
        else:
            print_v(f"\n---- SBP propagation step {step_id} ----")
            graph.propagate(
                step_size,
                thread_count,
            )

        print_v("Fetching results..")
        results_list = graph.get_results(thread_count)

        step_data = PropagationDataStep.new(
            results_list,
            key,
            step + step_size,
        )

        if propagation_data:
            propagation_data.add_step(step + step_size, step_data)

        print_v(f"Average entropy is {step_data.avg_entropy}.")
        print_v(f"Maximal entropy is {step_data.max_entropy}.")
        print_v("")
        print_v(f"{step_data.recovered_coefficients} coefficients recovered")

        n_key = len(key) // 2

        total_recovery_rate = step_data.correct_coefficients / len(key) * 100
        e_recovery_rate = step_data.correct_e_coefficients / n_key * 100
        s_recovery_rate = step_data.correct_s_coefficients / n_key * 100

        print_v(
            f"Correct e coefficients: "
            f"{step_data.correct_e_coefficients}/{n_key} "
            f"({e_recovery_rate:.2f}%)"
        )

        print_v(
            f"Correct s coefficients: "
            f"{step_data.correct_s_coefficients}/{n_key} "
            f"({s_recovery_rate:.2f}%)"
        )

        print_v(
            f"Recovered-chain e coefficients: "
            f"{step_data.recovered_e_coefficients}"
        )

        print_v(
            f"Recovered-chain s coefficients: "
            f"{step_data.recovered_s_coefficients}"
        )

        for poly_id in sorted(step_data.s_correct_by_poly):
            print_v(
                f"s{poly_id + 1}: "
                f"{step_data.s_correct_by_poly[poly_id]}/256 "
                f"correct coefficients"
            )

        if propagation_data:
            propagation_data.end_step_timer(step_id)

        step_time = time.perf_counter() - step_start

        print_v(f"Step {step_id} time: {step_time:.4f} seconds\n")
        print_v(f"Total key recovery rate: {total_recovery_rate:.2f}%")
        print_v(f"Secret s recovery rate: {s_recovery_rate:.2f}%")

        if step_data.guessed_key == key:
            print_v("Found correct key.")
            success = True

            conv_time = time.perf_counter() - bp_start
            print_v(f"Time to convergence: {conv_time:.4f} seconds")

            if propagation_data:
                propagation_data.bp_convergence_time = conv_time

            break

        if step_data.recovered_coefficients >= n_key:
            print_v("Found enough trusted coefficients.")
            print_v(
                f"Recovered {step_data.recovered_coefficients}/{n_key} "
                f"required trusted coefficients."
            )
            print_v("Stopping BP and invoking linear algebra / lattice solver.")

            success = True

            conv_time = time.perf_counter() - bp_start
            print_v(f"Time to convergence: {conv_time:.4f} seconds")

            if propagation_data:
                propagation_data.bp_convergence_time = conv_time

            break

        if step_data.correct_coefficients > best_correct:
            best_correct = step_data.correct_coefficients
            stagnation_counter = 0
        else:
            stagnation_counter += 1

        print_v(
            f"Best correct coefficients so far: {best_correct}; "
            f"no-improvement counter: {stagnation_counter}/5"
        )

        if stagnation_counter >= 5:
            print_v(
                "No improvement in correct coefficients for "
                "5 consecutive full iterations."
            )
            print_v("Aborting BP early.")
            break

    if propagation_data:
        propagation_data.set_end(datetime.now())

    total_bp_time = time.perf_counter() - bp_start
    print_v(f"Total BP time: {total_bp_time:.4f} seconds")

    if propagation_data:
        propagation_data.bp_total_time = total_bp_time

    if success:
        final_step = step_data
        n_key = len(key) // 2
        final_total_recovery = (
            final_step.correct_coefficients / len(key) * 100
        )
        final_e_recovery = (
            final_step.correct_e_coefficients / n_key * 100
        )
        final_s_recovery = (
            final_step.correct_s_coefficients / n_key * 100
        )

        print_v(f"Final BP total key recovery: {final_total_recovery:.2f}%")
        print_v(f"Final BP e recovery: {final_e_recovery:.2f}%")
        print_v(f"Final BP s recovery: {final_s_recovery:.2f}%")
        print_v("HBP alone: Success!")
    else:
        print_v("BP alone: Failure!")

    return success

def create_graph_inequalities(ineqs, dist):
    print_v("Building check graph..")

    g = check_bp.CheckGraph()
    g.add_var_nodes(dist)

    total = len(ineqs)

    certainly_correct = 0
    probabilistic = 0
    actually_wrong = 0

    final_le = 0
    final_ge = 0
    wrong_le = 0
    wrong_ge = 0

    for lineno, ineq in enumerate(ineqs):

        if ineq.sign == IneqType.LE:
            final_le += 1
        else:
            final_ge += 1

        if not ineq.is_correct:
            actually_wrong += 1
            if ineq.sign == IneqType.LE:
                wrong_le += 1
            else:
                wrong_ge += 1

        if ineq.p_correct < 1.0:
            probabilistic += 1

            g.add_inequality_prob(
                f"Line {lineno}",
                ineq.coefficients,
                ineq.b,
                ineq.sign == IneqType.LE,
                ineq.p_correct,
            )

        else:
            certainly_correct += 1

            g.add_inequality(
                f"Line {lineno}",
                ineq.coefficients,
                ineq.b,
                ineq.sign == IneqType.LE,
            )

        print_v(f"{lineno + 1}/{total}\t\t", end="\r")

    print_v("                                          ")
    print_v(f"Created {total} inequalities.")
    print_v(f"Certainly correct in graph : {certainly_correct}")
    print_v(f"Probabilistic in graph     : {probabilistic}")
    print_v(f"Actually wrong/flipped     : {actually_wrong}")
    print_v(f"Final graph LE inequalities: {final_le}")
    print_v(f"Final graph GE inequalities: {final_ge}")
    print_v(f"Wrong final LE inequalities: {wrong_le}")
    print_v(f"Wrong final GE inequalities: {wrong_ge}")

    print_v("Initializing graph..")
    g.ini()

    return g

#This is the function which produces the inequalities

def _parse_ineq_type(value):
    """Convert user input into IneqType."""
    if value is None:
        return None
    if value in (IneqType.LE, IneqType.GE):
        return value

    value = str(value).strip().lower()
    if value in ("le", "<=", "less", "smaller", "smallereq"):
        return IneqType.LE
    if value in ("ge", ">=", "greater", "larger", "greatereq"):
        return IneqType.GE

    raise ValueError("Inequality type must be 'le'/'<=' or 'ge'/'>='.")


def _validate_probability(name, value):
    if value is None:
        return None
    value = float(value)
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be in [0, 1].")
    return value


def _weaken_bound_with_offset(b, sign, offset):
    old_b = b

    if offset == 0:
        new_b = b

    elif sign == IneqType.LE:
        new_b = b + offset

    elif sign == IneqType.GE:
        new_b = b - offset

    else:
        raise ValueError("Unknown inequality sign.")

    return new_b


def _should_flip(idx, p_correct):
    """
    Deterministically mark approximately (1 - p_correct) fraction as wrong.

    This keeps your old code's deterministic style instead of introducing randomness.
    """
    if p_correct >= 1.0:
        return False
    if p_correct <= 0.0:
        return True

    wrong_rate = 1.0 - p_correct
    return ((idx + 1) * wrong_rate) >= (int(idx * wrong_rate) + 1)


def sample_inequalities(
    number_faults,
    p_correct=1.0,
    max_delta_v=None,
    num_certain_correct=None,
    default_sign=None,
    ineq_always_correct=None,
    p_le=None,
    p_ge=None,
    offset=0,
):
    if number_faults <= 0:
        raise ValueError("number_faults must be positive.")

    p_correct = _validate_probability("p_correct", p_correct)
    p_le = _validate_probability("p_le", p_correct if p_le is None else p_le)
    p_ge = _validate_probability("p_ge", p_correct if p_ge is None else p_ge)

    offset = int(offset)
    if offset < 0:
        raise ValueError("offset must be non-negative.")

    default_sign = _parse_ineq_type(default_sign)
    ineq_always_correct = _parse_ineq_type(ineq_always_correct)

    if num_certain_correct is None:
        num_certain_correct = 0 if p_correct < 1.0 else number_faults

    sample = python_kyber.KyberSample.generate(True)
    key = flatten_key(sample)
    lwe_instance = LWEInstance.from_mlwe(sample)

    print_v("Sampling inequalities..")
    print_v(
        f"kyber_version={version.KYBER_VERSION}, "
        f"number_faults={number_faults}, "
        f"p_le={p_le}, p_ge={p_ge}, "
        f"certainly_correct={num_certain_correct}, "
        f"max_delta_v={max_delta_v}, "
        f"inequality preference={default_sign}, "
        f"ineq_always_correct={ineq_always_correct}, "
        f"offset={offset}"
    )

    inequalities = []
    errors = 0
    filtered_cts = 0
    generated_ge = 0
    generated_le = 0
    accepted_ge = 0
    accepted_le = 0
    attempts = 0

    # while loop is important: if default_sign is used, we still return exactly
    # number_faults accepted inequalities rather than fewer inequalities.
    while len(inequalities) < number_faults:
        attempts += 1
        coeffs = None
        b = None
        first = True

        while coeffs is None:
            sample = python_kyber.KyberSample.generate_with_key(
                False, sample.pk, sample.sk, sample.e
            )
            coeffs, b = extract_inequality_coefficients(
                sample, max_delta_v=max_delta_v
            )
            if not first:
                filtered_cts += 1
            first = False

        sign = get_ineqsign(sample)

        if sign == IneqType.GE:
            generated_ge += 1
        else:
            generated_le += 1

        # Feature 1: sample only one inequality sign if requested.
        if default_sign is not None and sign != default_sign:
            continue

        # Feature 2: sign-dependent correctness probability.
        p_correct_ineq = p_le if sign == IneqType.LE else p_ge

        # Backward-compatible option: one sign can be always correct.
        if ineq_always_correct is not None and sign == ineq_always_correct:
            p_correct_ineq = 1.0

        is_correct = True
        idx = len(inequalities)

        # Preserve old num_certain_correct behavior for legacy runs.
        if idx < num_certain_correct:
            p_correct_ineq_for_graph = 1.0
        else:
            p_correct_ineq_for_graph = p_correct_ineq
            if _should_flip(idx - num_certain_correct, p_correct_ineq):
                is_correct = False
                errors += 1
                sign = IneqType.GE if sign == IneqType.LE else IneqType.LE

        # Feature 3: positive offset noise on b.
        # Apply after possible sign flip, so the final inequality remains weakened.
        b = _weaken_bound_with_offset(b, sign, offset)

        inequalities.append(
            Inequality(coeffs, sign, b, is_correct, p_correct_ineq_for_graph)
        )

        if sign == IneqType.GE:
            accepted_ge += 1
        else:
            accepted_le += 1

        print_v(f"{len(inequalities)}/{number_faults}\t\t", end="\r")

    assert check_inequalities(key, inequalities)

    print_v("                                          ")
    print_v(f"Number of inequalities: {len(inequalities)}")
    print_v(f"Generated LE before filtering: {generated_le}")
    print_v(f"Generated GE before filtering: {generated_ge}")
    print_v(f"Accepted LE: {accepted_le}")
    print_v(f"Accepted GE: {accepted_ge}")
    print_v(f"Wrong inequalities: {errors}")
    print_v(f"Filtered cts: {filtered_cts}")
    print_v(f"Sampling attempts: {attempts}")
    print_v("Finished sampling inequalities.")

    propagation_data = PropagationData.new(
        key, inequalities, filtered_cts, max_delta_v, lwe_instance
    )
    sys.stdout.flush()
    return propagation_data

def run_with_inequalities(
    propagation_data,
    steps,
    step_size,
    block_size,
    run_reduction,
    max_beta,
    add_fplll,
    use_best_step,
    max_enum,
):
    if len(propagation_data.steps) == 0:
        g = create_graph_inequalities(
            propagation_data.inequalities,
            bino(python_kyber.KyberConstants.ETA()),
        )
        success_bp = propagate(
            propagation_data.key,
            g,
            steps,
            step_size,
            propagation_data=propagation_data,
        )
    elif propagation_data.steps:
        steps = sorted(propagation_data.steps.items(), key=lambda x: x[0])
        success_bp = steps[-1][1].recovered_coefficients
    else:
        success_bp = None
    print("BP alone " + ("succeeded" if success_bp else "did not succeed") + ".")
    step_idx = (
        max(
            propagation_data.steps,
            key=lambda x: propagation_data.steps[x].correct_coefficients,
        )
        if use_best_step
        else -1
    )
    step_list = sorted(propagation_data.steps.items(), key=lambda x: x[0])
    pos = 0
    for idx, _ in reversed(step_list):
        if idx == step_idx:
            break
        pos += 1
    print_v(
        f"Using step {step_idx} which is on position {pos}, has {propagation_data.steps[step_idx].correct_coefficients} correct coefficients and {propagation_data.steps[step_idx].recovered_coefficients} recovered coefficients."
    )
    propagation_data.recovered_coefficients = propagation_data.steps[
        step_idx
    ].recovered_coefficients
    success = solve(
        propagation_data,
        block_size=block_size,
        run_reduction=run_reduction,
        max_beta=max_beta,
        perform=run_reduction,
        add_fplll=add_fplll,
        step=step_idx,
        max_enum=max_enum,
        step_rank=pos,
    )
    return success, propagation_data