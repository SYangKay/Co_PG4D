def renew_gaussian(metas, prediction):
    assert metas["single_train"] is True, "Only run renew_gaussian in single_train mode."

    batch_id_list = metas["batch_id_list"]
    voxel_xyz = metas['voxel_xyz']       # [B, X, Y, Z, 3]
    voxel_labels = metas['voxel_labels']  # [B, X, Y, Z]
    voxel_cam_mask = metas['voxel_cam_mask']     # [B, X, Y, Z]
    cav_representations= []
    cav_metas= []
    for i in range(len(batch_id_list)):
        rep_i = []
        for rep_layer in prediction:
            g = rep_layer["gaussian"]  # 原始多 CAV 的 GaussianPrediction
            means = g.means[i].unsqueeze(0)       
            original_means = g.original_means[i].unsqueeze(0) 
            scales = g.scales[i].unsqueeze(0) 
            rotations = g.rotations[i].unsqueeze(0) 
            semantics = g.semantics[i].unsqueeze(0) 
            opacities = g.opacities[i].unsqueeze(0) 
            GaussianClass = type(g)
            g_cav = GaussianClass(
                means=means,
                original_means=original_means,
                scales=scales,
                rotations=rotations,
                opacities=opacities,
                semantics=semantics,
            )
            rep_i.append({"gaussian": g_cav})
        metas_i = {
            "voxel_xyz": voxel_xyz[i : i + 1],          
            "voxel_labels": voxel_labels[i : i + 1],    
            "voxel_cam_mask": voxel_cam_mask[i : i + 1],    
        }
        cav_representations.append(rep_i)
        cav_metas.append(metas_i)
    loss_voxel_mask = None
    return {"scene_representations": cav_representations,
            "scene_metas": cav_metas,
            "loss_voxel_mask": loss_voxel_mask}
