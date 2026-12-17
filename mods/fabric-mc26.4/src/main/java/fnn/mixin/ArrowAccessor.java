package fnn.mixin;

import net.minecraft.world.entity.projectile.arrow.AbstractArrow;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Invoker;

// An arrow's in-ground flag, which a client reads from the entity data (fighter.js metadata 10)
@Mixin(AbstractArrow.class)
public interface ArrowAccessor {
    @Invoker("isInGround")
    boolean fnn$isInGround();
}
