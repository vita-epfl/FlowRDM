"""Add FlowRDM to the released fine-tuning script of FPO++.

    python apply_flowrdm.py <fpo-control>/manipulation_experiments

Reads ``finetune_online_rl.py`` of amazon-far/fpo-control at commit 8f460e4 and writes ``finetune_flowrdm.py`` next
to it: the same script with two options (``--flowrdm_step_size``, ``--flowrdm_noise_scale``) and five calls of the
``FlowRDM`` object of ``flowrdm_hooks.py``. Without ``--flowrdm_step_size`` and without ``FLOWRDM_SOFT_RESET=1`` in
the environment the written script computes what the released one computes. The released script is not part of this
repository; nothing else in the checkout is touched.
"""

import hashlib
import os
import sys

RELEASED_SHA256 = "548eaa6ced4f87e03d17c73f433b7b4ea99a560459e614149cc25fec62bd46f9"

# Lines of the released script (1-based) and the lines written after them.
AFTER = {
    34: "from flowrdm_hooks import FlowRDM\n",  # the last import
    159: "    # FlowRDM: the step size eta (None: the released FPO++ loss) and the scale of the sampler's initial noise\n"
         "    flowrdm_step_size: Optional[float] = None\n"
         "    flowrdm_noise_scale: float = 1.0\n",  # the last field of the configuration
    937: "    flowrdm = FlowRDM(cfg.flowrdm_step_size, cfg.flowrdm_noise_scale, cfg.seed, rank, device)\n"
         "    flowrdm.require_supported(cfg, actor_module.config, world_size)\n\n",  # before the rollout helper
    964: "        flowrdm.start_iteration(cfm_value_invalid_stored)\n",  # start of an iteration
    1132: "        flowrdm.form_groups(actor_module, b_obs_images, b_obs_state, b_actions, b_advantages, b_dones,\n"
          "                            iteration > cfg.n_iterations_train_only_value)\n",  # after the advantages and returns
    1338: "                policy_loss = flowrdm.policy_term(policy_loss)\n",  # after the policy term of the released loss
    1340: "                flowrdm.add_gradient(actor_module, mb_inds)\n",  # after the backward pass of a minibatch
}
# The line of the rollout helper that samples the action, and the line that takes its place.
REPLACED = {940: "        action, mdp_x_t_path = flowrdm.select_action(actor_module, obs, sde_sampling)\n"}


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = sys.argv[1]
    with open(os.path.join(folder, "finetune_online_rl.py"), "rb") as f:
        released = f.read()
    if hashlib.sha256(released).hexdigest() != RELEASED_SHA256:
        raise SystemExit("finetune_online_rl.py is not the file of commit 8f460e4: check out that commit of amazon-far/fpo-control")
    written = []
    for number, line in enumerate(released.decode("utf-8").splitlines(keepends=True), start=1):
        written.append(REPLACED.get(number, line))
        written.append(AFTER.get(number, ""))
    target = os.path.join(folder, "finetune_flowrdm.py")
    with open(target, "w", encoding="utf-8", newline="") as f:
        f.write("".join(written))
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
