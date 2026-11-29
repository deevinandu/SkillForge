The skill now pinches the rim away from the handle and gradually turns the held mug so the handle hole lines up with the peg, targeting the `collision:hand-mug` failures and handle-blind threading; this took the dev rate from 11/30 (37%) to 20/30 (67%).
It also pinches deeper (`grasp_depth` 18 mm to 30 mm), targeting the remaining `grasp_slip` failures, which took it to 29/30 (97%).
On 100 dev seeds the final skill scored 97/100, with one each of `grasp_slip`, `collision` (hand-stand_post) and `wrong_placement`; the original was only run on 30 dev seeds.
These results are sim only, on the Franka.
