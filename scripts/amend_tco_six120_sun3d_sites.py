"""Seal the blinded SUN3D physical-room audit and replace uncertain duplicate captures."""

from pathlib import Path

import prepare_tco_six120_sun3d as v1


EXCLUDED = {
    'brown_bm_4': 'Possibly the same Brown Biomedical corridor as brown_bm_1. The images show matching carpet, interoffice partitions, wood doors and overhead lighting.',
    'harvard_c6': 'Possibly the same Harvard room as harvard_c5. Matching red chairs, rectangular ring of tables, wood panelling and window architecture.',
    'harvard_c8': 'Possibly the same Harvard room as harvard_c5. Similar red chairs, wood panelling, tables and window architecture. Kept in the same conservative grouping.',
}
ADDITIONS = {
    'mit_dorm_next_sj': 'SUN3Dv1 identifies MIT Next House dorm. Blinded RGB shows a bedroom with a dresser and bed in a layout distinct from the selected residences and hotels.',
    'mit_lab_hj': 'SUN3Dv1 identifies MIT Lab HJ. Blinded RGB shows a blue-walled lab alcove and red doorway, unlike the MIT room 32-D507, TED lab or 76-417 captures.',
    'mit_w20_athena': 'SUN3Dv1 identifies MIT building W20 Athena. Blinded RGB shows the separated computer-cluster interior with partition walls, away from the other MIT camera sources.',
}
REVIEW = v1.PUBLIC / 'sun3d' / 'physical_site_review.json'
RELEASE = v1.PUBLIC / 'sun3d_v2_release.json'


def main():
    prior = v1.read(v1.RELEASE)
    metadata = v1.PUBLIC / 'sun3d' / 'inventory.json'
    inventory = v1.read(metadata)
    reviewed = {row[0][0]: v1.read(v1.SOURCE / 'receipts' / (row[0][0] + '.json'))
                for row in inventory['grouped_candidates']}
    if len(reviewed) != 24 or any(r['selector_sha256'] != v1.sha(v1.__file__) for r in reviewed.values()):
        raise ValueError('The audited source pool differs from the frozen intake')
    windows = [r for r in prior['windows'] if r['site_group'] not in EXCLUDED]
    windows.extend(reviewed[site]['row'] for site in ADDITIONS)
    if len(windows) != v1.COUNT or len({row['site_group'] for row in windows}) != v1.COUNT:
        raise ValueError('The audited panel requires 20 distinct site groups')
    rgb = [h for row in windows for h in row['rgb_sha256']]
    frame_ids = [frame for row in windows for frame in row['source_frame_ids']]
    if len(set(rgb)) != 100 or len(set(frame_ids)) != 100:
        raise ValueError('Duplicate accepted view')
    for row in windows:
        for role, field in [('model', 'input_file_sha256'), ('reference', 'reference_file_sha256')]:
            target = v1.PREP / 'sun3d' / role / (row['slug'] + '.npz')
            if v1.sha(target) != row[field]:
                raise ValueError(f'Immutable packet changed {target}')
    sheets = [v1.PREP / 'sun3d' / f'all_sites_review_{page}.jpg' for page in range(1, 4)]
    review = dict(criterion='Manual blinded comparison of all five source RGB frames at all 24 SUN3Dv1 location prefixes. '
                            'Treat uncertain physical identity as one site, retaining the first original member. Fill '
                            'vacancies from clearly different named spaces. Prefer new buildings when reserve rooms share one.',
                  original_release_sha256=v1.sha(v1.RELEASE), publisher_inventory_sha256=v1.sha(metadata),
                  inspected_location_prefixes=sorted(reviewed), input_contact_sheet_sha256={p.name: v1.sha(p) for p in sheets},
                  source_group_collapses={'brown_bm_1': ['brown_bm_4'], 'harvard_c5': ['harvard_c6', 'harvard_c8']},
                  excluded=EXCLUDED, added=ADDITIONS,
                  reserve={'mit_76_studyroom': 'Distinct studyroom and 76-417 wet-lab layouts in the same MIT building. '
                                               'Kept in reserve to prefer different buildings.'},
                  withheld_model_outcomes=True,
                  accepted_location_prefixes=[r['site_group'] for r in windows])
    v1.seal(REVIEW, review)
    selector = prior['selectors'] | {p.resolve().as_posix(): v1.sha(p) for p in (Path(__file__), REVIEW, v1.RELEASE)}
    amendment = dict(prior, windows=windows, selectors=selector, physical_site_audit_sha256=v1.sha(REVIEW),
                     original_release_sha256=v1.sha(v1.RELEASE),
                     original_selection_rule=prior['selection_rule'], selection_rule=review['criterion'],
                     retained_v1_sites=v1.COUNT - len(EXCLUDED), added_reserve_sites=len(ADDITIONS))
    v1.seal(RELEASE, amendment)
    print('Sealed', RELEASE, v1.sha(RELEASE), flush=True)


if __name__ == '__main__':
    main()
